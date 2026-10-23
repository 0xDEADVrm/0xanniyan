import argparse
import json
import sqlite3
from pathlib import Path
from app.audit import load_public_key, verify_database_state


def main():
    parser = argparse.ArgumentParser(description="Verify ECHOFORENSICS audit log")
    parser.add_argument("--db", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--public-key", required=True)
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    if not db_path.is_file():
        print(json.dumps({"valid": False, "error": "database file does not exist"}, indent=2))
        raise SystemExit(1)

    # Read-only URI prevents verification from creating or mutating a DB.
    uri = db_path.as_uri() + "?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True)
        con.row_factory = sqlite3.Row
        try:
            events = [json.loads(r["event_json"]) for r in con.execute(
                "SELECT event_json FROM audit_events ORDER BY sequence")]
            checkpoints = [json.loads(r["checkpoint_json"]) for r in con.execute(
                "SELECT checkpoint_json FROM checkpoints ORDER BY sequence")]
        finally:
            con.close()
        public_key = load_public_key(args.public_key)
        result = verify_database_state(events, checkpoints, public_key, args.anchor)
    except (sqlite3.Error, OSError, ValueError, KeyError) as exc:
        result = {"valid": False, "error": str(exc)}
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
