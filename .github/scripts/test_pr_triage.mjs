// Offline test for pr_triage.mjs with a mocked GitHub API: labels, comment, board, dry run and
// the issue-assignment gate's dry-run contract, run from the real workflow YAML.
// Usage: node .github/scripts/test_pr_triage.mjs
import fs from 'node:fs';
import { triage, parseResult, escapeText, LABELS, MARK, BOARD_MARK } from './pr_triage.mjs';

const OWNER = 'kornia', REPO = 'kornia-slam', BOT = 'github-actions[bot]';
const NOW = Date.parse('2026-12-08T12:00:00Z');
const RECENT = '2026-12-07T12:00:00Z', OLD = '2026-10-01T12:00:00Z';
const REQUIRED = ['Rustfmt', 'Test (workspace-default)'];
const GATE_YAML = fs.readFileSync(new URL('../workflows/issue-assignment.yml', import.meta.url), 'utf8');
const GOLDEN = (verdict, extra = {}) => JSON.stringify({ schema: 1, verdict, rows: { vio: verdict === 'identical' ? 'identical' : 'changed' }, first_diff_line: verdict === 'identical' ? null : 12, frame_ms_p50_base: 40.1, frame_ms_p50_head: 40.3, ...extra });

let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok ? '' : ' :: ' + detail}`);
  if (!ok) failures++;
};

function world() {
  return { prs: {}, files: {}, checks: {}, notes: {}, reviews: {}, comments: {}, commits: {}, events: {}, threads: {}, decision: {}, waiting: {}, issues: {}, board: [], writes: [], nextId: 1000 };
}

// A pull request whose checks all passed and whose golden result is identical.
function addPr(w, n, login, opts = {}) {
  const sha = `sha${n}`;
  w.prs[n] = {
    number: n, title: opts.title || `PR ${n}`, user: { login, type: opts.type || 'User' }, state: 'open',
    body: opts.body ?? `Closes #${n + 500}`, draft: Boolean(opts.draft), base: { ref: opts.base || 'main' }, head: { sha },
    labels: (opts.labels || []).map(name => ({ name })), mergeable: opts.mergeable ?? true, merged: false,
    additions: 10, deletions: 2, changed_files: 1, created_at: opts.activity || RECENT,
  };
  w.issues[n + 500] = { number: n + 500, state: 'open', assignees: [{ login }], labels: [{ name: 'status:in-progress' }], body: 'Issue text.', events: [{ event: 'assigned', actor: { login: 'edgarriba' }, assignee: { login }, assigner: { login: 'edgarriba' } }] };
  w.files[n] = opts.files || ['crates/kornia-slam/src/lib.rs'];
  const id = w.nextId++;
  w.checks[sha] = [
    ...REQUIRED.map((name, k) => ({ id: id * 10 + k, name, status: 'completed', conclusion: opts.red === name ? 'failure' : 'success' })),
    { id: id * 10 + 5, name: 'Golden (default output)', status: 'completed', conclusion: opts.golden === 'changed' ? 'failure' : 'success' },
  ];
  w.notes[id * 10 + 5] = [{ title: 'golden-result', message: opts.goldenMessage ?? GOLDEN(opts.golden || 'identical') }];
  w.reviews[n] = opts.reviews || [];
  w.comments[n] = [];
  w.commits[n] = [{ commit: { committer: { date: opts.activity || RECENT } } }];
  w.events[n] = opts.events || [];
  w.threads[n] = opts.unresolved || 0;
  w.decision[n] = opts.decision || null;
}

const err = (status) => Object.assign(new Error(`HTTP ${status}`), { status });
function mock(w) {
  const wr = (s) => w.writes.push(s);
  const labelsOf = (n) => (w.prs[n] ? w.prs[n].labels : []);
  const rest = {
    repos: { getContent: async () => ({ data: { content: Buffer.from('# owners\n* @edgarriba @ducha-aiki @cjpurackal\n').toString('base64') } }) },
    pulls: {
      list: async () => ({ data: Object.values(w.prs).filter(p => p.state === 'open').map(p => structuredClone(p)) }),
      get: async ({ pull_number }) => ({ data: structuredClone(w.prs[pull_number]) }),
      listFiles: async ({ pull_number }) => ({ data: w.files[pull_number].map(filename => ({ filename })) }),
      listReviews: async ({ pull_number }) => ({ data: w.reviews[pull_number] }),
      listCommits: async ({ pull_number }) => ({ data: w.commits[pull_number] }),
      update: async () => { throw new Error('unexpected pulls.update'); },
    },
    checks: {
      listForRef: async ({ ref }) => ({ data: w.checks[ref] || [] }),
      listAnnotations: async ({ check_run_id }) => ({ data: w.notes[check_run_id] || [] }),
    },
    actions: { listWorkflowRunsForRepo: async ({ head_sha }) => ({ data: { total_count: w.waiting[head_sha] ? 1 : 0 } }) },
    issues: {
      get: async ({ issue_number }) => {
        const i = w.issues[issue_number];
        if (!i) throw err(404);
        return { data: structuredClone(i) };
      },
      listEvents: async ({ issue_number }) => ({ data: w.events[issue_number] || w.issues[issue_number]?.events || [] }),
      listEventsForTimeline: async () => ({ data: [] }),
      listComments: async ({ issue_number }) => ({ data: structuredClone(w.comments[issue_number] || []) }),
      listForRepo: async ({ creator }) => ({ data: creator ? structuredClone(w.board) : [
        ...Object.values(w.issues).map(i => structuredClone(i)),
        ...Object.values(w.prs).map(p => ({ number: p.number, pull_request: {} })),
      ] }),
      addLabels: async ({ issue_number, labels }) => { wr(`add ${labels} #${issue_number}`); labelsOf(issue_number).push(...labels.map(name => ({ name }))); return { data: {} }; },
      removeLabel: async ({ issue_number, name }) => {
        wr(`remove ${name} #${issue_number}`);
        const l = labelsOf(issue_number), k = l.findIndex(x => x.name === name);
        if (k < 0) throw err(404);
        l.splice(k, 1); return { data: {} };
      },
      createComment: async ({ issue_number, body }) => { wr(`comment #${issue_number}`); w.comments[issue_number].push({ id: w.nextId++, user: { login: BOT }, body }); return { data: {} }; },
      updateComment: async ({ comment_id, body }) => {
        wr(`edit comment ${comment_id}`);
        Object.values(w.comments).flat().find(c => c.id === comment_id).body = body; return { data: {} };
      },
      create: async ({ title, body }) => { wr(`create issue ${title}`); const i = { number: 999, node_id: 'N999', body, title }; w.board.push(i); return { data: i }; },
      update: async ({ issue_number, body }) => { wr(`update issue #${issue_number}`); w.board.find(i => i.number === issue_number).body = body; return { data: {} }; },
    },
  };
  return {
    rest,
    paginate: async (fn, params) => (await fn(params)).data,
    request: async (route, p) => {
      if (route === 'GET /search/issues') return { data: { total_count: p.q.includes('veteran') ? 7 : 0 } };
      if (route.startsWith('GET /repos/{owner}/{repo}/rules/branches/')) return { data: [{ type: 'required_status_checks', parameters: { required_status_checks: REQUIRED.map(context => ({ context })) } }] };
      throw new Error(`unexpected ${route}`);
    },
    graphql: async (q, v) => {
      if (q.startsWith('mutation')) { wr('pin'); return {}; }
      return { repository: { pullRequest: { reviewDecision: w.decision[v.n], reviewThreads: { nodes: Array.from({ length: w.threads[v.n] }, () => ({ isResolved: false })) } } } };
    },
  };
}

function coreMock() {
  const c = { summary: '', warnings: [] };
  c.info = () => {}; c.notice = () => {}; c.warning = (m) => c.warnings.push(m);
  c.summary = { text: '', addRaw(t) { this.text += t; return this; }, async write() { return this; } };
  return c;
}

const context = (extra = {}) => ({ repo: { owner: OWNER, repo: REPO }, eventName: 'schedule', payload: { repository: { default_branch: 'main' } }, ...extra });
async function run(w, { live = true, ctx = context() } = {}) {
  const core = coreMock();
  w.writes = [];
  const r = await triage({ github: mock(w), context: ctx, core, gateYaml: GATE_YAML, live, now: NOW });
  return { ...r, core };
}
const labels = (w, n) => w.prs[n].labels.map(l => l.name).filter(l => l.startsWith('triage:'));
const comment = (w, n) => w.comments[n].find(c => c.body.startsWith(MARK));

// Every label, exactly one each, the core pull request untouched, and a second run writes nothing.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob', { golden: 'changed' });
  addPr(w, 3, 'carol', { labels: ['status:blocked'] });
  addPr(w, 4, 'dave', { red: 'Rustfmt', activity: OLD });
  addPr(w, 5, 'erin', { files: ['.github/workflows/pr-gates.yml'] });
  addPr(w, 6, 'frank', { body: 'No issue here.' });
  addPr(w, 7, 'grace', { draft: true, labels: [LABELS.ready, LABELS.blocked] });
  addPr(w, 8, 'veteran', { unresolved: 2 });
  addPr(w, 9, 'cjpurackal', { labels: [LABELS.ready] });
  addPr(w, 10, 'dependabot[bot]', { type: 'Bot' });
  const r = await run(w);
  check('ready: all green', labels(w, 1).join() === LABELS.ready, labels(w, 1));
  check('needs-author: golden changed', labels(w, 2).join() === LABELS.author && comment(w, 2).body.includes('golden: changed'), labels(w, 2));
  check('blocked: status:blocked', labels(w, 3).join() === LABELS.blocked, labels(w, 3));
  check('stale: red check, no author activity for 30 days', labels(w, 4).join() === LABELS.stale, labels(w, 4));
  check('blocked: edits gate files, golden not trusted', labels(w, 5).join() === LABELS.blocked && comment(w, 5).body.includes('not trusted'), labels(w, 5));
  check('blocked: assignment gate would close it', labels(w, 6).join() === LABELS.blocked && comment(w, 6).body.includes('assignment: it links no issue'), comment(w, 6)?.body);
  check('two triage labels become one', labels(w, 7).join() === LABELS.author, labels(w, 7));
  check('needs-author: unresolved threads; merged PRs counted', labels(w, 8).join() === LABELS.author && comment(w, 8).body.includes('| Merged PRs in the org | 7 |'), comment(w, 8)?.body);
  check('core PR: triage label removed, no comment', labels(w, 9).length === 0 && !comment(w, 9), labels(w, 9));
  check('bot PR: no label, no comment', labels(w, 10).length === 0 && !comment(w, 10));
  check('exactly one label on every non-core PR', [1, 2, 3, 4, 5, 6, 7, 8].every(n => labels(w, n).length === 1));
  check('one comment per non-core PR', [1, 2, 3, 4, 5, 6, 7, 8].every(n => w.comments[n].filter(c => c.body.startsWith(MARK)).length === 1));
  const board = w.board[0]?.body || '';
  check('board created and pinned once', w.board.length === 1 && w.writes.includes('pin') && board.startsWith(BOARD_MARK), r.writes);
  check('board sections', /### Ready for human \(1\)[\s\S]*- #1 /.test(board) && /### Needs a maintainer action \(1\)[\s\S]*- #5 /.test(board) && /### Stale \(1\)[\s\S]*- #4 /.test(board) && /### Core maintainers \(2\)[\s\S]*- #9 /.test(board), board);
  const again = await run(w);
  check('second run: 0 writes', again.writes === 0 && w.writes.length === 0, w.writes);
  w.prs[2].labels.push({ name: 'changes-defaults' });
  w.checks.sha2[2].conclusion = 'success';
  w.notes[w.checks.sha2[2].id] = [{ title: 'golden-result', message: GOLDEN('changed-allowed') }];
  await run(w);
  check('golden changed-allowed: ready, comment edited once', labels(w, 2).join() === LABELS.ready && w.writes.filter(x => x.startsWith('edit comment')).length === 1, w.writes);
}

// Dry run: nothing written, intended writes in the job summary.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'edgarriba');
  const r = await run(w, { live: false });
  check('dry run: 0 API writes', w.writes.length === 0, w.writes);
  check('dry run: summary lists the intended writes', r.core.summary.text.includes(`would add ${LABELS.ready} to #1`) && r.core.summary.text.includes('would comment on #1') && r.core.summary.text.includes('would create the board issue'), r.core.summary.text);
}

// Annotations are data: garbage and injected text read as unreadable and are never echoed.
{
  check('parse: valid golden', parseResult(GOLDEN('identical'), 'golden')?.verdict === 'identical');
  check('parse: unknown verdict', parseResult(GOLDEN('fine'), 'golden') === null);
  check('parse: string where a number goes', parseResult(GOLDEN('changed', { first_diff_line: '1; rm -rf' }), 'golden') === null);
  check('parse: unknown row', parseResult(GOLDEN('identical', { rows: { evil: 'identical' } }), 'golden') === null);
  check('parse: not JSON', parseResult('<img src=x> @everyone', 'golden') === null);
  check('parse: bench', parseResult('{"verdict":"regress","worst_slowdown":0.08}', 'bench')?.verdict === 'regress' && parseResult('{"verdict":"ok","worst_slowdown":"x"}', 'bench') === null);
  const w = world();
  addPr(w, 1, 'mallory', { goldenMessage: '{"schema":1,"verdict":"identical","rows":{"vio":"identical"},"first_diff_line":"@everyone <script>"}', title: 'Fix @everyone <b>|x|</b>' });
  await run(w);
  const body = comment(w, 1).body;
  check('injected annotation: unreadable, needs-author, not echoed', labels(w, 1).join() === LABELS.author && body.includes('| Golden (default output) | unreadable |') && !body.includes('everyone'), body);
  check('board title escaped, no mention', !w.board[0].body.includes('@everyone') && w.board[0].body.includes('\\<b\\>'), w.board[0].body);
  check('escapeText caps length', escapeText('x'.repeat(200)).length === 80);
}

// changes-defaults: dropped on a push by a non-core account, kept on a core push.
{
  const w = world();
  addPr(w, 1, 'alice', { labels: ['changes-defaults'] });
  addPr(w, 2, 'bob', { labels: ['changes-defaults'] });
  const sync = (n, sender) => context({ eventName: 'pull_request_target', payload: { action: 'synchronize', pull_request: { number: n }, sender: { login: sender }, repository: { default_branch: 'main' } } });
  await run(w, { ctx: sync(1, 'alice') });
  check('non-core push drops changes-defaults and says so', !w.prs[1].labels.some(l => l.name === 'changes-defaults') && comment(w, 1).body.includes('`changes-defaults` was removed'), w.writes);
  await run(w, { ctx: sync(2, 'ducha-aiki') });
  check('core push keeps changes-defaults', w.prs[2].labels.some(l => l.name === 'changes-defaults'), w.writes);
}

// The assignment gate's dry-run contract, from the real YAML: its summary lines are parsed.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob', { body: 'Closes #900' });
  const r = await run(w, { live: false });
  check('gate contract: unassigned link parsed from the real gate', r.log.some(l => l.startsWith('#2 @bob: triage:blocked (assignment: \\#900 does not exist')), r.log.join('\n'));
  check('gate contract: no warnings', r.core.warnings.length === 0, r.core.warnings);
}

if (failures) {
  console.log(`${failures} failed`);
  process.exit(1);
}
console.log('all passed');
