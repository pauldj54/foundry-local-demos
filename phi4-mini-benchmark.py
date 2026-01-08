import time
from openai import OpenAI

# CONFIGURATION
# ---------------------------------------------------------
BASE_URL = "http://localhost:5272/v1" 
API_KEY = "dummy" # Local servers usually ignore this
MODEL_NAME = "phi-4-mini-instruct-openvino-gpu:2" 
# ---------------------------------------------------------

def run_benchmark():
    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    print(f"--- Benchmarking Model: {MODEL_NAME} ---")
    print("Sending request...")

    # We use a long-ish prompt to ensure the model has to generate enough text to measure
    prompt = "Write a short poem about a laptop running artificial intelligence locally."

    start_time = time.perf_counter()
    first_token_time = None
    token_count = 0
    
    try:
        # Enable streaming to measure immediate latency
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            max_tokens=200, # Cap it to keep the test quick
            temperature=0.7
        )

        print("\n[Response Start]\n")
        
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                # Capture the time when the VERY first chunk arrives
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                
                print(content, end="", flush=True)
                token_count += 1 # Approximate: 1 chunk ~= 1 token usually

        end_time = time.perf_counter()
        print("\n\n[Response End]\n")

        # METRICS CALCULATION
        # -------------------
        total_duration = end_time - start_time
        ttft = first_token_time - start_time if first_token_time else 0
        generation_time = end_time - first_token_time if first_token_time else 0
        tps = token_count / generation_time if generation_time > 0 else 0

        print("-" * 30)
        print(f"📊 BENCHMARK RESULTS")
        print("-" * 30)
        print(f"Total Tokens Rx  : {token_count}")
        print(f"Time to 1st Token: {ttft:.4f} seconds (Latency)")
        print(f"Generation Speed : {tps:.2f} tokens/sec (Throughput)")
        print("-" * 30)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Tip: Check if your local server is running and the port is correct.")

if __name__ == "__main__":
    run_benchmark()