from models.ollama_model import OllamaModel

# Load llama3.2 3b model
llama32_model = OllamaModel(r'configs/llama3_2_3b.yaml')

conversation = []
response, conversation = llama32_model.chat("1+1=?", conversation)
print("Response 1: ", response)
# keep the previous conversation -- as a history
conversation.append({'role': 'user', 'content': 'previous result + 2 = ?'})
response, conversation = llama32_model.chat("", conversation)
print("Response 2: ", response)