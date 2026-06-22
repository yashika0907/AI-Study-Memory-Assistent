import json
import uuid
from datetime import datetime
import os

NOTES_FILE = "data/notes_store.json"

class NoteStore:
    """
    CRUD operations for notes persisted to a local JSON file.
    """
    def __init__(self):
        # Create data/ directory if it doesn't exist
        dir_name = os.path.dirname(NOTES_FILE)
        if dir_name and not os.path.exists(dir_name):
            try:
                os.makedirs(dir_name, exist_ok=True)
            except Exception as e:
                print(f"Error creating directory {dir_name}: {e}")
        
        # If NOTES_FILE doesn't exist, create it with initial structure
        if not os.path.exists(NOTES_FILE):
            self.notes = []
            self._save()
        else:
            self._load()
            
    def add_note(self, text: str, tag: str, token_count: int, embedding_index: int) -> dict:
        """
        Create note dict with: id=str(uuid.uuid4()), text, tag, 
        timestamp=datetime.now().isoformat(), token_count, embedding_index
        """
        note = {
            "id": str(uuid.uuid4()),
            "text": text,
            "tag": tag,
            "timestamp": datetime.now().isoformat(),
            "token_count": token_count,
            "embedding_index": embedding_index
        }
        self.notes.append(note)
        self._save()
        return note

    def get_all_notes(self) -> list[dict]:
        """Return self.notes (list of note dicts)"""
        return self.notes

    def get_note_by_id(self, note_id: str) -> dict | None:
        """Find and return note with matching id, or None"""
        for note in self.notes:
            if note["id"] == note_id:
                return note
        return None

    def delete_note(self, note_id: str) -> bool:
        """
        Remove note with matching id from self.notes
        Re-index all notes: update embedding_index sequentially (0, 1, 2...)
        Call self._save()
        Return True if deleted, False if not found
        """
        found = False
        new_notes = []
        for note in self.notes:
            if note["id"] == note_id:
                found = True
            else:
                new_notes.append(note)
        
        if not found:
            return False
            
        # Re-index all notes sequentially to match new FAISS positions
        for i, note in enumerate(new_notes):
            note["embedding_index"] = i
            
        self.notes = new_notes
        self._save()
        return True

    def get_notes_by_tag(self, tag: str) -> list[dict]:
        """Return notes where note["tag"] == tag (case-insensitive)"""
        return [note for note in self.notes if note["tag"].lower() == tag.lower()]

    def get_all_tags(self) -> list[str]:
        """Return sorted list of unique tags from all notes"""
        tags = set(note["tag"] for note in self.notes if note.get("tag"))
        return sorted(list(tags))

    def get_total_count(self) -> int:
        """Return len(self.notes)"""
        return len(self.notes)

    def _save(self) -> None:
        """
        Write {"notes": self.notes, "total_notes": len(self.notes), 
        "last_updated": datetime.now().isoformat()} to NOTES_FILE as JSON
        """
        data = {
            "notes": self.notes,
            "total_notes": len(self.notes),
            "last_updated": datetime.now().isoformat()
        }
        try:
            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            # Propagate or print error depending on requirements.
            # In Streamlit, UI elements will handle Exceptions, but note_store itself should propagate file errors.
            raise IOError(f"Could not save notes file to {NOTES_FILE}: {e}")

    def _load(self) -> None:
        """Read NOTES_FILE, set self.notes = data["notes"]"""
        try:
            with open(NOTES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.notes = data.get("notes", [])
        except Exception as e:
            # Initialize empty notes list in case of corruption or read error
            self.notes = []
            raise IOError(f"Could not load notes file from {NOTES_FILE}: {e}")
