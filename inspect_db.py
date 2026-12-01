
import sqlite3

conn = sqlite3.connect("database.db")
cursor = conn.cursor()

cursor.execute("PRAGMA table_info(results)")

columns = cursor.fetchall()

print("Columns in results table:")
for column in columns:
    print("Name:", column[1], "| Type:", column[2])

cursor.execute("SELECT COUNT(*) FROM results")
print("\nTotal records:", cursor.fetchone()[0])
cursor.execute("SELECT COUNT(*) FROM results")
print("\nTotal records:", cursor.fetchone()[0])
conn.close()
