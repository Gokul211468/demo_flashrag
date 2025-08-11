import json
import os
from typing import Dict, Any

class ConfigManager:
    """Manage RAG configuration files"""
    
    def __init__(self, config_dir: str = "configs/"):
        self.config_dir = config_dir
        os.makedirs(config_dir, exist_ok=True)
    
    def save_config(self, config: Dict[str, Any], filename: str):
        """Save configuration to file"""
        config_path = os.path.join(self.config_dir, filename)
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def load_config(self, filename: str) -> Dict[str, Any]:
        """Load configuration from file"""
        if not filename.startswith(self.config_dir):
            config_path = os.path.join(self.config_dir, filename)
        else:
            config_path = filename
            
        with open(config_path, 'r') as f:
            return json.load(f)
    
    def list_configs(self) -> list:
        """List available configuration files"""
        configs = []
        for file in os.listdir(self.config_dir):
            if file.endswith('.json'):
                configs.append(file)
        return configs