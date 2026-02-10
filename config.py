from dotenv import load_dotenv
load_dotenv()

model="ollama/gpt-oss:120b-cloud"
base_ollama_url: str = "http://localhost:11434"
temperature: float = 0.2
max_llm_retries: int = 2

backend_port : int= 8000
frontend_port :int = 8001
backend_url : str = f"http://localhost:{backend_port}/api"
frontend_url : str = f"http://localhost:{frontend_port}"