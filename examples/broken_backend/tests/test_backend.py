import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import db


def test_add_and_find():
    conn = db.connect()
    db.add_user(conn, "ada")
    assert db.find_user(conn, "ada") == [("ada", "user")]


def test_count():
    conn = db.connect()
    db.add_user(conn, "ada")
    assert db.safe_count(conn) == 1
