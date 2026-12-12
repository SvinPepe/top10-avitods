"""Local research journal. One immutable proposal can have multiple attempts."""
from contextlib import closing, contextmanager
import json
import sqlite3
from urllib.parse import urlsplit


SCHEMA = """
CREATE TABLE IF NOT EXISTS ideas (
    id TEXT PRIMARY KEY COLLATE NOCASE,
    parent TEXT REFERENCES ideas(id),
    sources TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    author TEXT NOT NULL,
    config TEXT NOT NULL,
    registered_utc TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE UNIQUE INDEX IF NOT EXISTS one_proposal_per_config ON ideas(config);
CREATE TABLE IF NOT EXISTS literature (
    idea TEXT PRIMARY KEY REFERENCES ideas(id), papers TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY, recommendation TEXT NOT NULL, summary TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cycles (
    id TEXT PRIMARY KEY COLLATE NOCASE, state TEXT NOT NULL,
    updated_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY COLLATE NOCASE,
    idea TEXT NOT NULL REFERENCES ideas(id),
    status TEXT NOT NULL CHECK(status IN ('running','completed','failed','interrupted')),
    started_utc TEXT, finished_utc TEXT,
    manifest TEXT NOT NULL,
    metrics TEXT, verdict TEXT, error TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS one_worker ON runs(status) WHERE status='running';
CREATE TABLE IF NOT EXISTS reviews (
    run TEXT NOT NULL REFERENCES runs(id),
    decision TEXT NOT NULL CHECK(decision IN ('explore','park','retest','stop')),
    conclusion TEXT NOT NULL, next_step TEXT NOT NULL,
    created_utc TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


@contextmanager
def journal(paths):
    folder = paths.outputs / "research"
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(folder / "memory.sqlite3", timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        yield db


@contextmanager
def worker(paths):
    """OS-backed lock, released on process exit. Readers can still access the journal."""
    with closing(sqlite3.connect(paths.outputs / "research" / "worker.lock", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Research worker is busy") from exc
        yield


def get_idea(db, name):
    row = db.execute("SELECT * FROM ideas WHERE id=?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown hypothesis: {name}")
    papers = db.execute("SELECT papers FROM literature WHERE idea=?", (row["id"],)).fetchone()
    return dict(dict(row), config=json.loads(row["config"]), sources=json.loads(row["sources"]),
                references=json.loads(papers[0]) if papers else [])


def validate_references(papers):
    if not isinstance(papers, list) or len(papers) > 3:
        raise ValueError("Expected up to three references")
    urls = set()
    for paper in papers:
        if (not isinstance(paper, dict) or set(paper) != {"title", "url", "finding", "limitation"}
                or not all(isinstance(v, str) and v.strip() for v in paper.values())):
            raise ValueError("Incomplete publication reference")
        url = paper["url"]
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or any(ch.isspace() for ch in url) or url in urls):
            raise ValueError("Expected distinct HTTPS publication URLs")
        urls.add(url)


def insert_idea(db, name, parent, sources, hypothesis, author, config):
    if not all(isinstance(v, str) and v.strip() for v in (hypothesis, author)):
        raise ValueError("Provide a hypothesis and author")
    # Links must already exist. With immutable proposals, this also prevents cycles.
    parent = get_idea(db, parent)["id"] if parent is not None else None
    sources = [get_idea(db, ref)["id"] for ref in sources]
    if parent in sources or len(set(sources)) != len(sources):
        raise ValueError("Repeated source")
    encoded = encode(config)
    existing = db.execute("SELECT id FROM ideas WHERE config=?", (encoded,)).fetchone()
    if existing:
        raise ValueError(f"Already registered as {existing[0]}. Use a new run ID to repeat")
    db.execute("INSERT INTO ideas(id,parent,sources,hypothesis,author,config) VALUES(?,?,?,?,?,?)",
               (name, parent, encode(sources), hypothesis, author, encoded))


def start(db, run, idea, manifest):
    with db:
        db.execute("""INSERT INTO runs(id,idea,status,started_utc,manifest)
                      VALUES(?,?,'running',CURRENT_TIMESTAMP,?)""", (run, idea, encode(manifest)))


def finish(db, run, status, *, manifest=None, metrics=None, verdict=None, error=None):
    with db:
        changed = db.execute("""
            UPDATE runs SET status=?, finished_utc=CURRENT_TIMESTAMP,
                manifest=coalesce(?,manifest), metrics=?, verdict=?, error=?
            WHERE id=? AND status='running'
        """, (status, encode(manifest) if manifest else None, encode(metrics) if metrics else None,
              verdict, error, run))
        if changed.rowcount != 1:
            raise ValueError("Expected an active run")


def review(db, run, decision, conclusion, next_step):
    if not conclusion.strip() or not next_step.strip():
        raise ValueError("Provide a conclusion and next step")
    with db:
        changed = db.execute("""
            INSERT INTO reviews(run,decision,conclusion,next_step)
            SELECT id,?,?,? FROM runs WHERE id=? AND status!='running'
        """, (decision, conclusion, next_step, run))
        if changed.rowcount != 1:
            raise ValueError("Expected a finished run")


def brief(db):
    """Compact handoff. Include negative results and unsuccessful attempts."""
    ideas = {}
    for row in db.execute("SELECT id FROM ideas ORDER BY rowid"):
        item = get_idea(db, row["id"])
        item["runs"] = []
        ideas[item["id"]] = item
    for row in db.execute("SELECT * FROM runs ORDER BY rowid"):
        run = dict(row)
        manifest = json.loads(run.pop("manifest"))
        run["commit"] = manifest["git"]["commit"]
        run["artifacts"] = manifest["artifacts"]
        if run["metrics"]:
            run["metrics"] = json.loads(run["metrics"])
        run["reviews"] = [dict(r) for r in db.execute(
            "SELECT * FROM reviews WHERE run=? ORDER BY rowid", (run["id"],))]
        ideas[run["idea"]]["runs"].append(run)
    return list(ideas.values())


def tree(ideas, parent=None, level=0):
    for item in ideas:
        if item["parent"] != parent:
            continue
        prefix = "  " * level
        sources = " + ".join(item["sources"])
        link = f" [+ {sources}]" if sources else ""
        yield f"{prefix}{item['id']}{link}  {item['hypothesis']}"
        for run in item["runs"]:
            line = f"{prefix}  - {run['id']}  {run['status']}"
            if m := run["metrics"]:
                line += (f"  NDCG={m['ndcg']:.6f}  vs E11={m['delta']:+.6f}"
                         f"  Recall={m['contact_recall']:.2%}  {run['verdict']}")
            if run["reviews"]:
                line += "  -> " + run["reviews"][-1]["decision"]
            yield line
        yield from tree(ideas, item["id"], level + 1)
