"""
Database Migration: Add relationship_description column
Run this once to update your existing database
"""

import sqlite3
from pathlib import Path

def migrate():
    db_path = Path(__file__).parent / "reply_genius.db"
    
    if not db_path.exists():
        print("✅ No existing database found - will be created with new schema")
        return
    
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    
    #Check if column exists
    cursor.execute("PRAGMA table_info(conversations)")
    columns = [row[1] for row in cursor.fetchall()]
    
    if 'relationship_description' in columns:
        print("✅ Column 'relationship_description' already exists")
    else:
        print("Adding 'relationship_description' column...")
        cursor.execute("""
            ALTER TABLE conversations 
            ADD COLUMN relationship_description TEXT DEFAULT ''
        """)
        conn.commit()
        print("✅ Migration complete!")
    
    conn.close()

if __name__ == "__main__":
    print("="*60)
    print("🔧 Database Migration - Add Relationship Description")
    print("="*60)
    migrate()
    print("="*60)
