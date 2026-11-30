import sys
import os

# Add the project root to sys.path so we can import our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "..", "..", "OneDrive", "Desktop", "VS Code", "Machine Learning", "BrainRotLM")))

# If the above absolute path is too fragile, I'll just use the current workspace path which I know is 
# c:\Users\aayud\OneDrive\Desktop\VS Code\Machine Learning\BrainRotLM
# But since I'm running from the workspace root usually, I can just do:
sys.path.append(os.getcwd())

from core.script_generator import ScriptGenerator
from config.settings import settings

def test_gen():
    # Resolve LLM provider from ENV
    if settings.ENV == "CLOUD":
        print("Using CLOUD (Groq) provider...")
        from providers.llm.groq_llm import GroqLLMProvider
        llm_provider = GroqLLMProvider()
    else:
        print("Using LOCAL (Ollama) provider...")
        from providers.llm.ollama_llm import OllamaLLMProvider
        llm_provider = OllamaLLMProvider()

    script_gen = ScriptGenerator(llm_provider)
    
    topic = "Backpropagation in Deep Learning"
    voice = "dwight"
    
    print(f"\n--- Testing ScriptGenerator ---")
    print(f"Topic: {topic}")
    print(f"Voice: {voice}")
    print("-------------------------------\n")
    
    result = script_gen.generate_script(
        topic=topic,
        voice=voice,
        min_words=100,
        max_words=200
    )
    
    print("\n" + "=" * 70)
    print("  PARSED SCRIPT:")
    print("=" * 70)
    print(result.script)
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("  PARSED IMAGE QUERIES:")
    print("=" * 70)
    for i, q in enumerate(result.image_queries, 1):
        print(f"Q{i}: {q}")
    print("=" * 70)
    
    print(f"\nWord count: {len(result.script.split())}")

if __name__ == "__main__":
    test_gen()
