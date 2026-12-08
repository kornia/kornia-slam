// PR triage: one label, one comment and one board line per open pull request, recomputed from
// the live state on every run (stateless). Called by .github/workflows/pr-triage.yml through
// actions/github-script; never runs pull request code. Text from pull requests (titles, check
// annotations) is data: titles are escaped, annotations parsed as strict JSON and never echoed.
// Test: node .github/scripts/test_pr_triage.mjs

export const LABELS = {
  ready: 'triage:ready-for-human',
  author: 'triage:needs-author',
  blocked: 'triage:blocked',
  stale: 'triage:stale',
};
export const MARK = '<!-- pr-triage -->';
export const BOARD_MARK = '<!-- pr-triage-board -->';
export const BOARD_TITLE = 'PR triage board';
export const STALE_DAYS = 30;
const BOT = 'github-actions[bot]';
const CODERABBIT = 'coderabbitai[bot]';
const GOLDEN = 'Golden (default output)';
const BENCH = 'Bench (base vs head)';
const DAY = 24 * 3600 * 1000;
const GOLDEN_VERDICTS = ['identical', 'changed', 'changed-allowed', 'unstable', 'invalid', 'skipped'];
const GOLDEN_ROWS = ['identical', 'changed', 'unstable', 'error'];
const BENCH_VERDICTS = ['no-benches', 'no-benches-in-base', 'skipped', 'ok', 'inconclusive', 'regress'];

const same = (a, b) => String(a).toLowerCase() === String(b).toLowerCase();
const gateFile = (f) => f.startsWith('.github/') || f.startsWith('scripts/eval/') || f === 'CODEOWNERS' || f.endsWith('/CODEOWNERS');

// The catch-all line of CODEOWNERS: `* @a @b`.
export function coreFromCodeowners(text) {
  const line = text.split('\n').find(l => /^\*\s/.test(l.trim()));
  return line ? line.trim().split(/\s+/).slice(1).map(x => x.replace(/^@/, '')).filter(x => !x.includes('/')) : [];
}

// The issue-assignment gate's script: block, run as its own dispatch dry run. Reused as is so the
// two never disagree; a github proxy throws on any write in case the gate's dry run ever writes.
export function extractScript(yaml) {
  const lines = yaml.split('\n');
  const start = lines.findIndex(l => /^\s+script: \|\s*$/.test(l));
  if (start < 0) throw new Error('no script: block');
  const indent = lines[start + 1].match(/^\s*/)[0].length;
  const body = [];
  for (const l of lines.slice(start + 1)) {
    if (l.trim() !== '' && l.match(/^\s*/)[0].length < indent) break;
    body.push(l.slice(indent));
  }
  return body.join('\n');
}

const WRITE = /^(create|update|delete|add|remove|set|lock|unlock|merge|replace|request|dismiss|submit|pin|unpin|transfer)/;
export function readOnly(github) {
  const ns = (target) => new Proxy(target, {
    get: (t, name) => (typeof name === 'string' && WRITE.test(name) && typeof t[name] === 'function')
      ? () => { throw new Error(`read-only: ${name}`); }
      : t[name],
  });
  const rest = new Proxy(github.rest, { get: (t, name) => ns(t[name]) });
  return new Proxy(github, {
    get: (t, name) => {
      if (name === 'rest') return rest;
      if (name === 'graphql') return (q, v) => { if (/^\s*mutation/.test(q)) throw new Error('read-only: mutation'); return t.graphql(q, v); };
      if (name === 'request') return (route, p) => { if (!/^GET /.test(route)) throw new Error(`read-only: ${route}`); return t.request(route, p); };
      return t[name];
    },
  });
}

// `- #N @user reason` lines of the gate's dry-run summary: pull requests it would close.
export async function assignmentProblems(github, context, gateYaml) {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const run = new AsyncFunction('github', 'context', 'core', extractScript(gateYaml));
  let summary = '';
  const quiet = () => {};
  const core = {
    info: quiet, notice: quiet, warning: quiet, debug: quiet, setFailed: quiet,
    summary: { addRaw(t) { summary += t; return this; }, async write() { return this; } },
  };
  const ctx = { eventName: 'workflow_dispatch', repo: context.repo, payload: { inputs: { dry_run: 'true' }, sender: { login: BOT } } };
  await run(readOnly(github), ctx, core);
  const out = new Map();
  for (const m of summary.matchAll(/^- #(\d+) @(\S+) (.+)$/gm)) out.set(Number(m[1]), m[3]);
  return out;
}

// A check annotation as strict JSON with whitelisted enums and numbers; else null.
export function parseResult(message, kind) {
  let v;
  try { v = JSON.parse(message); } catch { return null; }
  if (!v || typeof v !== 'object' || Array.isArray(v)) return null;
  const num = (x) => x === null || x === undefined || (typeof x === 'number' && Number.isFinite(x));
  if (kind === 'golden') {
    if (v.schema !== 1 || !GOLDEN_VERDICTS.includes(v.verdict)) return null;
    if (!v.rows || typeof v.rows !== 'object' || Array.isArray(v.rows)) return null;
    const rows = {};
    for (const [k, s] of Object.entries(v.rows)) {
      if (!['vio', 'orb', 'ba'].includes(k) || !GOLDEN_ROWS.includes(s)) return null;
      rows[k] = s;
    }
    if (![v.first_diff_line, v.frame_ms_p50_base, v.frame_ms_p50_head].every(num)) return null;
    return { verdict: v.verdict, rows, first_diff_line: v.first_diff_line ?? null };
  }
  if (!BENCH_VERDICTS.includes(v.verdict)) return null;
  if (!num(v.worst_slowdown)) return null;
  return { verdict: v.verdict, worst_slowdown: v.worst_slowdown ?? null };
}

// Titles and logins are pull request text: no markup, no mentions, bounded length.
export function escapeText(s, max = 80) {
  const t = String(s).replace(/[\r\n]+/g, ' ').replace(/@/g, '').replace(/[\\`*_[\]<>|#~!]/g, (c) => '\\' + c);
  return t.length > max ? t.slice(0, max - 1) + '…' : t;
}

async function gather(github, owner, repo, pr, ctx) {
  const n = pr.number;
  const { data: full } = await github.rest.pulls.get({ owner, repo, pull_number: n });
  const files = (await github.paginate(github.rest.pulls.listFiles, { owner, repo, pull_number: n, per_page: 100 })).map(f => f.filename);
  const runs = await github.paginate(github.rest.checks.listForRef, { owner, repo, ref: full.head.sha, per_page: 100 });
  const latest = new Map();
  for (const r of runs) {
    const prev = latest.get(r.name);
    if (!prev || r.id > prev.id) latest.set(r.name, r);
  }
  const reviews = await github.paginate(github.rest.pulls.listReviews, { owner, repo, pull_number: n, per_page: 100 });
  const comments = await github.paginate(github.rest.issues.listComments, { owner, repo, issue_number: n, per_page: 100 });
  const commits = await github.paginate(github.rest.pulls.listCommits, { owner, repo, pull_number: n, per_page: 100 });
  const events = await github.paginate(github.rest.issues.listEvents, { owner, repo, issue_number: n, per_page: 100 });
  const { data: waiting } = await github.rest.actions.listWorkflowRunsForRepo({ owner, repo, head_sha: full.head.sha, status: 'action_required', per_page: 1 });
  const q = `query($o:String!,$r:String!,$n:Int!){repository(owner:$o,name:$r){pullRequest(number:$n){reviewDecision reviewThreads(first:100){nodes{isResolved}}}}}`;
  const g = (await github.graphql(q, { o: owner, r: repo, n })).repository.pullRequest;
  const result = async (name, title, kind) => {
    const run = latest.get(name);
    if (!run) return { state: 'missing' };
    if (run.status !== 'completed') return { state: 'pending' };
    const notes = await github.paginate(github.rest.checks.listAnnotations, { owner, repo, check_run_id: run.id, per_page: 100 });
    const note = notes.find(a => a.title === title);
    return { state: run.conclusion, parsed: note ? parseResult(note.message, kind) : null };
  };
  const login = pr.user.login;
  if (!ctx.merged.has(login)) {
    const { data } = await github.request('GET /search/issues', { q: `org:${owner} is:pr is:merged author:${login}`, per_page: 1 });
    ctx.merged.set(login, data.total_count);
  }
  const rabbit = reviews.filter(r => r.user && r.user.login === CODERABBIT).pop();
  const by = (who) => [
    ...comments.filter(c => c.user && who(c.user.login)).map(c => c.created_at),
    ...reviews.filter(r => r.user && who(r.user.login)).map(r => r.submitted_at),
  ];
  const authorDates = [...by(l => same(l, login)), ...commits.map(c => c.commit?.committer?.date), full.created_at].filter(Boolean);
  const coreDates = by(ctx.isCore).filter(Boolean);
  const lastLabel = events.filter(e => e.label && e.label.name === 'changes-defaults' && (e.event === 'labeled' || e.event === 'unlabeled')).pop();
  return {
    pr: full, files, latest, reviews, comments, events,
    golden: await result(GOLDEN, 'golden-result', 'golden'),
    bench: await result(BENCH, 'bench-result', 'bench'),
    waiting: waiting.total_count > 0,
    reviewDecision: g.reviewDecision,
    unresolved: g.reviewThreads.nodes.filter(t => !t.isResolved).length,
    merged: ctx.merged.get(login),
    rabbit: rabbit ? { state: rabbit.state, onHead: rabbit.commit_id === full.head.sha } : null,
    lastAuthor: authorDates.sort().pop(),
    lastCore: coreDates.sort().pop() || null,
    defaultsDroppedByBot: Boolean(lastLabel && lastLabel.event === 'unlabeled' && lastLabel.actor && lastLabel.actor.login === BOT),
  };
}

// The label and the rows of the comment for one non-core pull request.
export function classify(info, { required, assignment, now, mainBranch }) {
  const { pr } = info;
  const blocked = [], author = [], maintainer = [];
  const rows = [];
  const labels = pr.labels.map(l => l.name);
  if (labels.includes('status:blocked')) blocked.push('labelled `status:blocked`');
  if (pr.base.ref !== mainBranch) blocked.push(`base is \`${escapeText(pr.base.ref, 40)}\`, not \`${mainBranch}\``);
  if (assignment) blocked.push(`assignment: ${escapeText(assignment, 160)}`);
  const gates = info.files.filter(gateFile);
  if (gates.length) maintainer.push(`edits gate files (${gates.length}): a core maintainer reviews them; golden and bench results are not trusted`);
  if (info.waiting) maintainer.push('a workflow run awaits a maintainer\'s approval');
  if (pr.draft) author.push('draft');
  for (const name of required) {
    const run = info.latest.get(name);
    const state = !run ? 'missing' : run.status !== 'completed' ? 'pending' : run.conclusion;
    rows.push([name, state, 'required']);
    if (state !== 'success' && state !== 'pending' && state !== 'skipped' && state !== 'neutral' && !info.waiting) author.push(`required check ${name}: ${state}`);
  }
  const trusted = gates.length === 0;
  const g = info.golden;
  const gv = g.parsed ? g.parsed.verdict : g.state === 'missing' || g.state === 'pending' ? g.state : 'unreadable';
  const gdetail = !trusted ? 'not trusted: the PR edits gate files'
    : g.parsed && g.parsed.first_diff_line ? `first differing pose: line ${g.parsed.first_diff_line}` : '';
  rows.push([GOLDEN, gv, gdetail]);
  if (trusted && ['changed', 'invalid', 'unstable', 'unreadable'].includes(gv) && g.state !== 'pending') author.push(`golden: ${gv}`);
  const b = info.bench;
  const bv = b.parsed ? b.parsed.verdict : b.state === 'missing' || b.state === 'pending' ? b.state : 'unreadable';
  rows.push([BENCH, bv, !trusted ? 'not trusted: the PR edits gate files' : 'advisory']);
  if (trusted && bv === 'regress') author.push('bench: regression');
  if (pr.mergeable === false) author.push('merge conflict');
  if (info.reviewDecision === 'CHANGES_REQUESTED') author.push('open change request');
  if (info.rabbit && info.rabbit.state === 'CHANGES_REQUESTED') author.push('CodeRabbit requested changes');
  if (info.unresolved > 0) author.push(`${info.unresolved} unresolved review threads`);
  rows.push(['CodeRabbit', info.rabbit ? info.rabbit.state.toLowerCase() : 'none', info.rabbit && !info.rabbit.onHead ? 'on an older commit' : '']);
  rows.push(['Size', `+${pr.additions} -${pr.deletions}`, `${pr.changed_files} files`]);
  rows.push(['Merged PRs in the org', String(info.merged), '']);
  const inactive = (now - Date.parse(info.lastAuthor)) / DAY >= STALE_DAYS;
  let label;
  // Gate-file edits and runs awaiting approval block too: only a maintainer can clear them.
  if (blocked.length || maintainer.length) label = LABELS.blocked;
  else if (author.length) label = inactive ? LABELS.stale : LABELS.author;
  else label = LABELS.ready;
  return { label, blocked, author, maintainer, rows };
}

const NEXT = {
  [LABELS.ready]: 'Next: a maintainer reviews this pull request.',
  [LABELS.author]: 'Next: the author fixes the items above.',
  [LABELS.stale]: `Next: the author fixes the items above; nothing from the author for ${STALE_DAYS} days.`,
  [LABELS.blocked]: 'Next: resolve the blocking items above first.',
};

export function commentBody(c, droppedDefaults) {
  const lines = [MARK, '### PR triage', '', '| check | result | detail |', '|---|---|---|'];
  for (const [a, b, d] of c.rows) lines.push(`| ${a} | ${b} | ${d} |`);
  lines.push('');
  for (const x of c.blocked) lines.push(`- Blocked: ${x}`);
  for (const x of c.maintainer) lines.push(`- Maintainer: ${x}`);
  for (const x of c.author) lines.push(`- Author: ${x}`);
  if (droppedDefaults) lines.push('- `changes-defaults` was removed after a push by an account that is not a core maintainer; a core maintainer adds it again after checking the new commits.');
  lines.push('', `Label: \`${c.label}\`. ${NEXT[c.label]}`, '', '<sub>Recomputed on every pull request event, check run and daily; this comment is edited in place.</sub>');
  return lines.join('\n');
}

export function boardBody(entries) {
  const line = (e) => `- #${e.number} ${escapeText(e.title)} (${escapeText(e.login, 40)})${e.why ? ': ' + escapeText(e.why, 120) : ''}`;
  const section = (title, list) => [`### ${title} (${list.length})`, '', ...(list.length ? list.map(line) : ['- none']), ''];
  const by = (pred) => entries.filter(pred).sort((a, b) => a.number - b.number);
  return [
    BOARD_MARK, '## Open pull requests by whose turn it is', '',
    ...section('Ready for human', by(e => e.label === LABELS.ready)),
    ...section('Needs a maintainer action', by(e => e.maintainerAction)),
    ...section('Needs author', by(e => e.label === LABELS.author)),
    ...section('Blocked', by(e => e.label === LABELS.blocked && !e.maintainerAction)),
    ...section('Stale', by(e => e.label === LABELS.stale)),
    ...section('Core maintainers', by(e => e.core)),
    '<sub>Maintained by the PR triage workflow; edits are overwritten.</sub>',
  ].join('\n');
}

export async function triage({ github, context, core, gateYaml, live, now = Date.now() }) {
  const { owner, repo } = context.repo;
  const mainBranch = context.payload?.repository?.default_branch || 'main';
  const log = [];
  let writes = 0;
  const write = async (what, fn) => {
    log.push(`${live ? 'did' : 'would'} ${what}`);
    writes++;
    if (live) return fn();
  };
  const { data: owners } = await github.rest.repos.getContent({ owner, repo, path: '.github/CODEOWNERS', ref: mainBranch });
  const CORE = coreFromCodeowners(Buffer.from(owners.content, 'base64').toString('utf8'));
  const isCore = (l) => CORE.some(c => same(c, l));
  const { data: rules } = await github.request('GET /repos/{owner}/{repo}/rules/branches/{branch}', { owner, repo, branch: mainBranch });
  const required = rules.filter(r => r.type === 'required_status_checks')
    .flatMap(r => r.parameters.required_status_checks.map(c => c.context));
  let assignment = new Map();
  try {
    assignment = await assignmentProblems(github, context, gateYaml);
  } catch (e) {
    core.warning(`assignment dry run failed: ${e.message}`);
  }
  const ctx = { merged: new Map(), isCore };
  const pulls = await github.paginate(github.rest.pulls.list, { owner, repo, state: 'open', per_page: 100 });
  const event = context.eventName === 'pull_request_target' ? context.payload : null;
  const entries = [];
  for (const pr of pulls) {
    const login = pr.user.login;
    const names = pr.labels.map(l => l.name);
    const triageLabels = names.filter(l => l.startsWith('triage:') && Object.values(LABELS).includes(l));
    if (isCore(login) || pr.user.type === 'Bot') {
      for (const l of triageLabels) await write(`remove ${l} from #${pr.number}`, () => github.rest.issues.removeLabel({ owner, repo, issue_number: pr.number, name: l }));
      entries.push({ number: pr.number, title: pr.title, login, core: true });
      continue;
    }
    const info = await gather(github, owner, repo, pr, ctx);
    let dropped = info.defaultsDroppedByBot;
    if (event && event.action === 'synchronize' && event.pull_request.number === pr.number
        && !isCore(event.sender.login) && names.includes('changes-defaults')) {
      await write(`remove changes-defaults from #${pr.number}`, () => github.rest.issues.removeLabel({ owner, repo, issue_number: pr.number, name: 'changes-defaults' }));
      dropped = true;
    }
    const c = classify(info, { required, assignment: assignment.get(pr.number), now, mainBranch });
    for (const l of triageLabels.filter(l => l !== c.label)) await write(`remove ${l} from #${pr.number}`, () => github.rest.issues.removeLabel({ owner, repo, issue_number: pr.number, name: l }));
    if (!triageLabels.includes(c.label)) await write(`add ${c.label} to #${pr.number}`, () => github.rest.issues.addLabels({ owner, repo, issue_number: pr.number, labels: [c.label] }));
    const body = commentBody(c, dropped);
    const mine = info.comments.find(x => x.user && x.user.login === BOT && (x.body || '').startsWith(MARK));
    if (!mine) await write(`comment on #${pr.number}`, () => github.rest.issues.createComment({ owner, repo, issue_number: pr.number, body }));
    else if (mine.body !== body) await write(`edit the comment on #${pr.number}`, () => github.rest.issues.updateComment({ owner, repo, comment_id: mine.id, body }));
    const why = [...c.blocked, ...c.maintainer, ...c.author][0] || '';
    entries.push({ number: pr.number, title: pr.title, login, label: c.label, why, maintainerAction: c.maintainer.length > 0 && c.label === LABELS.blocked && !c.blocked.length });
    log.push(`#${pr.number} @${login}: ${c.label}${why ? ' (' + why + ')' : ''}`);
  }
  const board = boardBody(entries);
  const issues = await github.paginate(github.rest.issues.listForRepo, { owner, repo, state: 'open', creator: BOT, per_page: 100 });
  const existing = issues.find(i => !i.pull_request && (i.body || '').startsWith(BOARD_MARK));
  if (!existing) {
    const made = await write('create the board issue', () => github.rest.issues.create({ owner, repo, title: BOARD_TITLE, body: board }));
    if (live && made) {
      try {
        await github.graphql('mutation($id:ID!){pinIssue(input:{issueId:$id}){issue{number}}}', { id: made.data.node_id });
      } catch (e) {
        core.info(`could not pin the board: ${e.message}`);
      }
    }
  } else if (existing.body !== board) {
    await write(`edit the board #${existing.number}`, () => github.rest.issues.update({ owner, repo, issue_number: existing.number, body: board }));
  }
  await core.summary.addRaw([
    `### PR triage: ${live ? 'live' : 'dry run'}`, '', `${pulls.length} open pull requests, ${writes} writes.`, '',
    ...log.map(l => `- ${l}`), '', '<details><summary>Board</summary>', '', board, '', '</details>', '',
  ].join('\n')).write();
  return { writes, log, board };
}
