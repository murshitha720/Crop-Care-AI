import sqlite3

def init_db():
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_name TEXT,
        disease TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()


def save_prediction(image_name, disease, confidence):
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO history (image_name, disease, confidence)
    VALUES (?, ?, ?)
    """, (image_name, disease, confidence))

    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect("predictions.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM history ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows
