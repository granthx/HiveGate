"""Tiny data layer."""
import sqlite3


def connect(path=":memory:"):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE IF NOT EXISTS users (name TEXT, role TEXT)")
    return conn


def add_user(conn, name, role="user", tags=[]):
    conn.execute("INSERT INTO users VALUES (?, ?)", (name, role))
    tags.append(name)
    return tags


def find_user(conn, name):
    cur = conn.cursor()
    cur.execute(f"SELECT name, role FROM users WHERE name = '{name}'")
    return cur.fetchall()


def safe_count(conn):
    try:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    except:
        return 0
