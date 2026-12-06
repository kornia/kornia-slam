//! A reader for the `.npz` files numpy's `savez` writes: a stored (not
//! deflated) zip of `.npy` arrays, here little-endian `<i8` or `<f8` in C
//! order. Anything else is refused rather than guessed.

use std::collections::HashMap;
use std::path::Path;

type Error = Box<dyn std::error::Error>;

/// One array: its shape and its values in C order.
#[derive(Debug, Clone, PartialEq)]
pub enum NpyArray {
    I64 { shape: Vec<usize>, values: Vec<i64> },
    F64 { shape: Vec<usize>, values: Vec<f64> },
}

const LOCAL_HEADER: u32 = 0x0403_4b50;
const ZIP64_EXTRA: u16 = 0x0001;

/// The arrays of `path` by name, `.npy` dropped.
pub fn read(path: &Path) -> Result<HashMap<String, NpyArray>, Error> {
    let bytes = std::fs::read(path)?;
    entries(&bytes).map_err(|e| format!("{}: {e}", path.display()).into())
}

fn entries(bytes: &[u8]) -> Result<HashMap<String, NpyArray>, Error> {
    let mut arrays = HashMap::new();
    let mut at = 0;
    while u32_at(bytes, at).ok() == Some(LOCAL_HEADER) {
        let flags = u16_at(bytes, at + 6)?;
        let method = u16_at(bytes, at + 8)?;
        if method != 0 || flags & 0x8 != 0 {
            return Err("only stored zip entries with their sizes in the header (np.savez)".into());
        }
        let mut size = u64::from(u32_at(bytes, at + 18)?);
        let name_len = usize::from(u16_at(bytes, at + 26)?);
        let extra_len = usize::from(u16_at(bytes, at + 28)?);
        let name = slice(bytes, at + 30, name_len)?;
        let extra = slice(bytes, at + 30 + name_len, extra_len)?;
        if size == u64::from(u32::MAX) {
            size = zip64_size(extra)?;
        }
        let start = at + 30 + name_len + extra_len;
        let data = slice(bytes, start, usize::try_from(size)?)?;
        let name = std::str::from_utf8(name)?;
        arrays.insert(name.trim_end_matches(".npy").to_string(), npy(data)?);
        at = start + data.len();
    }
    Ok(arrays)
}

/// The compressed size of a zip64 extra field (after the uncompressed one).
fn zip64_size(mut extra: &[u8]) -> Result<u64, Error> {
    while extra.len() >= 4 {
        let (id, len) = (u16_at(extra, 0)?, usize::from(u16_at(extra, 2)?));
        if id == ZIP64_EXTRA {
            return u64_at(extra, 4 + 8);
        }
        extra = extra.get(4 + len..).unwrap_or_default();
    }
    Err("a zip64 size without its extra field".into())
}

fn npy(data: &[u8]) -> Result<NpyArray, Error> {
    if slice(data, 0, 6)? != b"\x93NUMPY" {
        return Err("not an .npy array".into());
    }
    let (header_len, offset) = match data.get(6) {
        Some(1) => (usize::from(u16_at(data, 8)?), 10),
        Some(2 | 3) => (usize::try_from(u32_at(data, 8)?)?, 12),
        _ => return Err("unknown .npy version".into()),
    };
    let header = std::str::from_utf8(slice(data, offset, header_len)?)?;
    if !header.contains("'fortran_order': False") {
        return Err("a Fortran-order .npy array".into());
    }
    let shape = shape(header)?;
    let bytes = shape
        .iter()
        .try_fold(8usize, |n, &d| n.checked_mul(d))
        .ok_or("an .npy shape too large")?;
    let body = slice(data, offset + header_len, bytes)?;
    let words = body.chunks_exact(8).map(|w| {
        let mut b = [0u8; 8];
        b.copy_from_slice(w);
        b
    });
    if header.contains("'descr': '<i8'") {
        let values = words.map(i64::from_le_bytes).collect();
        Ok(NpyArray::I64 { shape, values })
    } else if header.contains("'descr': '<f8'") {
        let values = words.map(f64::from_le_bytes).collect();
        Ok(NpyArray::F64 { shape, values })
    } else {
        Err(format!("an .npy dtype other than <i8 or <f8: {header}").into())
    }
}

fn shape(header: &str) -> Result<Vec<usize>, Error> {
    let inner = header
        .split_once("'shape': (")
        .and_then(|(_, rest)| rest.split_once(')'))
        .ok_or("an .npy header without a shape")?
        .0;
    inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| Ok(s.parse()?))
        .collect()
}

fn slice(bytes: &[u8], at: usize, len: usize) -> Result<&[u8], Error> {
    at.checked_add(len)
        .and_then(|end| bytes.get(at..end))
        .ok_or_else(|| "truncated .npz".into())
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16, Error> {
    let b = slice(bytes, at, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, Error> {
    let b = slice(bytes, at, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64, Error> {
    let mut b = [0u8; 8];
    b.copy_from_slice(slice(bytes, at, 8)?);
    Ok(u64::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn npy_bytes(descr: &str, shape: &str, body: &[u8]) -> Vec<u8> {
        let header =
            format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}\n");
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend((header.len() as u16).to_le_bytes());
        out.extend(header.as_bytes());
        out.extend(body);
        out
    }

    /// A stored entry as numpy writes it: zip64 sizes in the extra field.
    fn entry(name: &str, data: &[u8]) -> Vec<u8> {
        let mut out = LOCAL_HEADER.to_le_bytes().to_vec();
        out.extend([20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend(u32::MAX.to_le_bytes());
        out.extend(u32::MAX.to_le_bytes());
        out.extend((name.len() as u16).to_le_bytes());
        out.extend(20u16.to_le_bytes());
        out.extend(name.as_bytes());
        out.extend(ZIP64_EXTRA.to_le_bytes());
        out.extend(16u16.to_le_bytes());
        out.extend((data.len() as u64).to_le_bytes());
        out.extend((data.len() as u64).to_le_bytes());
        out.extend(data);
        out
    }

    #[test]
    fn reads_the_arrays_np_savez_writes() {
        let ints: Vec<u8> = [7i64, -3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let floats: Vec<u8> = [0.5f64, 1.0, 2.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut zip = entry("a_ns.npy", &npy_bytes("<i8", "(2,)", &ints));
        zip.extend(entry("m.npy", &npy_bytes("<f8", "(1, 2, 2)", &floats)));
        zip.extend(0x0201_4b50u32.to_le_bytes());
        let arrays = entries(&zip).unwrap();
        assert_eq!(
            arrays["a_ns"],
            NpyArray::I64 {
                shape: vec![2],
                values: vec![7, -3]
            }
        );
        assert_eq!(
            arrays["m"],
            NpyArray::F64 {
                shape: vec![1, 2, 2],
                values: vec![0.5, 1.0, 2.0, 4.0]
            }
        );
    }

    #[test]
    fn other_dtypes_and_truncation_are_refused() {
        let zip = entry("x.npy", &npy_bytes("<f4", "(1,)", &[0; 4]));
        assert!(entries(&zip).is_err());
        let mut zip = entry("x.npy", &npy_bytes("<i8", "(2,)", &[0; 16]));
        zip.truncate(zip.len() - 1);
        assert!(entries(&zip).is_err());
    }

    #[test]
    fn an_overflowing_shape_is_refused() {
        let zip = entry(
            "x.npy",
            &npy_bytes("<i8", "(4611686018427387904, 4)", &[0; 16]),
        );
        assert!(entries(&zip).is_err());
    }
}
