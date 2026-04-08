import sqlite3, os

db_path = "database.db"
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
conn.execute("""CREATE TABLE results (
    id INTEGER PRIMARY KEY,
    model_name TEXT,
    dataset TEXT,
    accuracy REAL
)""")
conn.commit()
conn.close()

# verify
conn2 = sqlite3.connect(db_path)
cols = conn2.execute("PRAGMA table_info(results)").fetchall()
conn2.close()
print("Schema:", cols)
