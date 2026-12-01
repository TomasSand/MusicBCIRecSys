import os
import csv
import json
from typing import List, Dict, Optional, Tuple

from sqlite3 import Connection, Error, connect
from log_candy import log_info, log_result, log_error


class SQLiteDBService:
    
    def __init__(self):
        """Initialize the SQLiteDB instance."""
        self.conn: Connection = None
    
    def connect(
        self,
        csv_path: str = "datasets/lastfm_umap24_filtered/lastfm_umap24_filtered.item_details",
        db_path: str = "db/tracks.db",
        regenerate: bool = False
    ) -> None:
        """Create a SQLite database with all required tables.
        
        Args:
            csv_path (str): Path to the CSV file containing track data.
            db_path (str): Path to the SQLite database file.
            regenerate (bool): Whether to regenerate the database if it already exists.
        """
        
        # If the database already exists and regenerate is False, skip creation
        if os.path.exists(db_path) and not regenerate:
            log_info(f"Database already exists at: {db_path}. Connecting...")
            self.conn = connect(db_path)
            return
        
        # Create db directory if it doesn't exist
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Create connection
        self.conn = connect(db_path)
        cursor = self.conn.cursor()
        
        # Create User table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                deleted_at TIMESTAMP DEFAULT NULL
            )
        ''')
        
        # Create UserHistory table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_history (
                user_id TEXT PRIMARY KEY,
                track_ids TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')
        
        # Create Track table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS tracks (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                artist TEXT NOT NULL,
                album TEXT
            )
        ''')
        
        # Create RecModel table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS rec_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE
            )
        ''')
        
        # Create Experiment table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                model_id INTEGER NOT NULL,
                history TEXT NOT NULL,
                recommendations TEXT,
                feedbacks TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (model_id) REFERENCES rec_models(id)
            )
        ''')
        
        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_track_name ON tracks(name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_artist_name ON tracks(artist)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_name ON users(name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_experiment_user ON experiments(user_id)')
        
        # Read CSV and insert track data
        if os.path.exists(csv_path):
            with open(csv_path, 'r', encoding='utf-8') as csvfile:
                csv_reader = csv.DictReader(csvfile)
                
                tracks_data = []
                for row in csv_reader:
                    tracks_data.append((
                        row['id'].strip(),
                        row['track_name'].strip(),
                        row['artist_name'].strip(),
                        row.get('album_name', '').strip() or None
                    ))
                
                cursor.executemany(
                    'INSERT OR IGNORE INTO tracks (id, name, artist, album) VALUES (?, ?, ?, ?)',
                    tracks_data
                )
                
            cursor.execute('SELECT COUNT(*) FROM tracks')
            count = cursor.fetchone()[0]
            log_result(f"Total tracks inserted: {count}")
        
        self.conn.commit()
        log_result(f"Database created successfully at: {db_path}")
    
    # ==================== User Operations ====================
    
    def create_user(self, user_id: str, name: str) -> bool:
        """Create a new user."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('INSERT INTO users (id, name) VALUES (?, ?)', (user_id, name))
            self.conn.commit()
            return True
        except Error as e:
            log_error(f"Error creating user: {e}")
            return False
    
    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Get user by ID."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name FROM users WHERE id = ? AND deleted_at IS NULL', (user_id,))
            row = cursor.fetchone()
            if row:
                return {"id": row[0], "name": row[1]}
            return None
        except Error as e:
            log_error(f"Error fetching user: {e}")
            return None
    
    def get_user_by_name(self, name: str) -> Optional[Dict]:
        """Get user by name."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name FROM users WHERE name = ? AND deleted_at IS NULL', (name,))
            row = cursor.fetchone()
            if row:
                return {"id": row[0], "name": row[1]}
            return None
        except Error as e:
            log_error(f"Error fetching user by name: {e}")
            return None
    
    def get_all_users(self) -> List[Dict]:
        """Get all users."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name FROM users WHERE deleted_at IS NULL ORDER BY name')
            rows = cursor.fetchall()
            return [{"id": row[0], "name": row[1]} for row in rows]
        except Error as e:
            log_error(f"Error fetching users: {e}")
            return []
    
    def update_user_name(self, user_id: str, new_name: str) -> bool:
        """Update user name."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('UPDATE users SET name = ? WHERE id = ?', (new_name, user_id))
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error updating user: {e}")
            return False
    
    def delete_user(self, user_id: str) -> bool:
        """Soft delete a user and remove their history."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('UPDATE users SET deleted_at = CURRENT_TIMESTAMP WHERE id = ?', (user_id,))
            # Also delete user history
            cursor.execute('DELETE FROM user_history WHERE user_id = ?', (user_id,))
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error deleting user: {e}")
            return False
    
    # ==================== User History Operations ====================
    
    def get_user_history(self, user_id: str) -> Optional[List[str]]:
        """Get user's track history."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT track_ids FROM user_history WHERE user_id = ?', (user_id,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            return None
        except Error as e:
            log_error(f"Error fetching user history: {e}")
            return None
    
    def update_user_history(self, user_id: str, track_ids: List[str]) -> bool:
        """Update or create user's track history."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                '''INSERT INTO user_history (user_id, track_ids, updated_at)
                   VALUES (?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(user_id) DO UPDATE SET
                   track_ids = excluded.track_ids,
                   updated_at = CURRENT_TIMESTAMP''',
                (user_id, json.dumps(track_ids))
            )
            self.conn.commit()
            return True
        except Error as e:
            log_error(f"Error updating user history: {e}")
            return False
    
    def delete_user_history(self, user_id: str) -> bool:
        """Delete user's track history."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('DELETE FROM user_history WHERE user_id = ?', (user_id,))
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error deleting user history: {e}")
            return False
    
    # ==================== Track Operations ====================
    
    def search_tracks(self, terms: List[str], limit: int = 100) -> List[Dict]:
        """Search for tracks in the database based on given terms."""
        try:
            cursor = self.conn.cursor()
            
            conditions = []
            params = []
            for term in terms:
                conditions.append("(name LIKE ? OR artist LIKE ?)")
                params.extend([f"%{term}%", f"%{term}%"])
            
            where_clause = " AND ".join(conditions)
            params.append(limit)
            
            sql_query = f"""
                SELECT id, name, artist, album 
                FROM tracks 
                WHERE {where_clause}
                ORDER BY name
                LIMIT ?
            """
            
            cursor.execute(sql_query, params)
            results = cursor.fetchall()
            
            return [
                {
                    "id": row[0],
                    "track_name": row[1],
                    "artist_name": row[2],
                    "album": row[3]
                }
                for row in results
            ]
        except Error as e:
            log_error(f"Database error: {e}")
            return []
    
    def get_track_by_id(self, track_id: str) -> Optional[Dict]:
        """Get track by ID."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name, artist, album FROM tracks WHERE id = ?', (track_id,))
            row = cursor.fetchone()
            if row:
                return {
                    "id": row[0],
                    "track_name": row[1],
                    "artist_name": row[2],
                    "album": row[3]
                }
            return None
        except Error as e:
            log_error(f"Error fetching track: {e}")
            return None
    
    def get_tracks_by_ids(self, track_ids: List[str]) -> List[Dict]:
        """Get multiple tracks by IDs in a single query."""
        try:
            if not track_ids:
                return []
            
            cursor = self.conn.cursor()
            placeholders = ','.join('?' * len(track_ids))
            query = f'SELECT id, name, artist, album FROM tracks WHERE id IN ({placeholders})'
            
            cursor.execute(query, track_ids)
            rows = cursor.fetchall()
            
            return [
                {
                    "id": row[0],
                    "track_name": row[1],
                    "artist_name": row[2],
                    "album": row[3]
                }
                for row in rows
            ]
        except Error as e:
            log_error(f"Error fetching tracks by IDs: {e}")
            return []
    
    # ==================== RecModel Operations ====================
    
    def create_rec_model(self, name: str) -> Optional[int]:
        """Create a new recommendation model."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('INSERT INTO rec_models (name) VALUES (?)', (name,))
            self.conn.commit()
            return cursor.lastrowid
        except Error as e:
            log_error(f"Error creating rec model: {e}")
            return None
    
    def get_rec_model_by_name(self, name: str) -> Optional[Dict]:
        """Get recommendation model by name."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name FROM rec_models WHERE name = ?', (name,))
            row = cursor.fetchone()
            if row:
                return {"id": row[0], "name": row[1]}
            return None
        except Error as e:
            log_error(f"Error fetching rec model: {e}")
            return None
    
    def get_all_rec_models(self) -> List[Dict]:
        """Get all recommendation models."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('SELECT id, name FROM rec_models ORDER BY name')
            rows = cursor.fetchall()
            return [{"id": row[0], "name": row[1]} for row in rows]
        except Error as e:
            log_error(f"Error fetching rec models: {e}")
            return []
    
    # ==================== Experiment Operations ====================
    
    def create_experiment(
        self,
        user_id: str,
        model_id: int,
        history: List[str],
        recommendations: Optional[List[str]] = None,
        feedbacks: Optional[List[int]] = None
    ) -> Optional[int]:
        """Create a new experiment."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                '''INSERT INTO experiments (user_id, model_id, history, recommendations, feedbacks)
                   VALUES (?, ?, ?, ?, ?)''',
                (
                    user_id,
                    model_id,
                    json.dumps(history),
                    json.dumps(recommendations) if recommendations else None,
                    json.dumps(feedbacks) if feedbacks else None
                )
            )
            self.conn.commit()
            return cursor.lastrowid
        except Error as e:
            log_error(f"Error creating experiment: {e}")
            return None
    
    def get_experiment_by_id(self, experiment_id: int) -> Optional[Dict]:
        """Get experiment by ID."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                '''SELECT id, user_id, model_id, history, recommendations, feedbacks, created_at
                   FROM experiments WHERE id = ?''',
                (experiment_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "id": row[0],
                    "user_id": row[1],
                    "model_id": row[2],
                    "history": json.loads(row[3]),
                    "recommendations": json.loads(row[4]) if row[4] else None,
                    "feedbacks": json.loads(row[5]) if row[5] else None,
                    "created_at": row[6]
                }
            return None
        except Error as e:
            log_error(f"Error fetching experiment: {e}")
            return None
    
    def get_experiments_by_user(self, user_id: str) -> List[Dict]:
        """Get all experiments for a user."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                '''SELECT id, user_id, model_id, history, recommendations, feedbacks, created_at
                   FROM experiments WHERE user_id = ? ORDER BY created_at DESC''',
                (user_id,)
            )
            rows = cursor.fetchall()
            return [
                {
                    "id": row[0],
                    "user_id": row[1],
                    "model_id": row[2],
                    "history": json.loads(row[3]),
                    "recommendations": json.loads(row[4]) if row[4] else None,
                    "feedbacks": json.loads(row[5]) if row[5] else None,
                    "created_at": row[6]
                }
                for row in rows
            ]
        except Error as e:
            log_error(f"Error fetching experiments: {e}")
            return []
    
    def get_latest_experiment_by_user(self, user_id: str) -> Optional[Dict]:
        """Get the most recent experiment for a user."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                '''SELECT id, user_id, model_id, history, recommendations, feedbacks, created_at
                   FROM experiments WHERE user_id = ? ORDER BY created_at DESC LIMIT 1''',
                (user_id,)
            )
            row = cursor.fetchone()
            if row:
                return {
                    "id": row[0],
                    "user_id": row[1],
                    "model_id": row[2],
                    "history": json.loads(row[3]),
                    "recommendations": json.loads(row[4]) if row[4] else None,
                    "feedbacks": json.loads(row[5]) if row[5] else None,
                    "created_at": row[6]
                }
            return None
        except Error as e:
            log_error(f"Error fetching latest experiment: {e}")
            return None
    
    def update_experiment_recommendations(
        self,
        experiment_id: int,
        recommendations: List[str]
    ) -> bool:
        """Update experiment recommendations."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE experiments SET recommendations = ? WHERE id = ?',
                (json.dumps(recommendations), experiment_id)
            )
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error updating experiment recommendations: {e}")
            return False
    
    def update_experiment_feedbacks(
        self,
        experiment_id: int,
        feedbacks: List[int]
    ) -> bool:
        """Update experiment feedbacks."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE experiments SET feedbacks = ? WHERE id = ?',
                (json.dumps(feedbacks), experiment_id)
            )
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error updating experiment feedbacks: {e}")
            return False
    
    def update_experiment_history(
        self,
        experiment_id: int,
        history: List[str]
    ) -> bool:
        """Update experiment history."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                'UPDATE experiments SET history = ? WHERE id = ?',
                (json.dumps(history), experiment_id)
            )
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error updating experiment history: {e}")
            return False
    
    def delete_experiment(self, experiment_id: int) -> bool:
        """Delete an experiment."""
        try:
            cursor = self.conn.cursor()
            cursor.execute('DELETE FROM experiments WHERE id = ?', (experiment_id,))
            self.conn.commit()
            return cursor.rowcount > 0
        except Error as e:
            log_error(f"Error deleting experiment: {e}")
            return False
    
    # ==================== Utility ====================
    
    def close(self) -> None:
        """Close the SQLite database connection."""
        if self.conn:
            self.conn.close()
            log_info("Database connection closed.")
        else:
            log_info("No database connection to close.")
