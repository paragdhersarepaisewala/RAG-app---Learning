from langchain_core.messages import HumanMessage, AIMessage

class HistoryManager:
    """Manages chat history separated by user session IDs."""
    
    def __init__(self):
        # Using a dictionary to store memory for each session
        # In a real production app, you might use Redis or a database
        self.sessions = {}
        
    def get_history(self, session_id: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]
        
    def add_interaction(self, session_id: str, user_input: str, ai_response: str):
        history = self.get_history(session_id)
        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=ai_response))
        
    def clear_history(self, session_id: str):
        if session_id in self.sessions:
            self.sessions[session_id] = []

# Singleton instance to be used across the app
session_manager = HistoryManager()
