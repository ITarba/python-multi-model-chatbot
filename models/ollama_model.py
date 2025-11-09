import ollama
import yaml

'''
Supported models:
    - llama3.2:3b
        Config file: configs/llama3_2_3b.yaml
    -      
'''

class OllamaModel:
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        try:
            self.model_name = self.config.get('model_name')
            self.temperature = self.config.get('temperature', 0.7)
            self.max_tokens = self.config.get('max_tokens', 512)
            self.system_prompt = self.config.get('system_prompt', '')
        except Exception:
            pass

    def chat(self, user_message: str, conversation=None):
        if conversation is None:
            conversation = []

        if self.system_prompt:
            conversation.insert(0, {'role': 'system', 'content': self.system_prompt})

        conversation.append({'role': 'user', 'content': user_message})

        response = ollama.chat(
            model=self.model_name,
            messages=conversation
        )

        conversation.append(response['message'])
        return response['message']['content'], conversation
