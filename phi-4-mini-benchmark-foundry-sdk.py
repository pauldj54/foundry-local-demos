import time
from azure.ai.inference import ChatCompletionsClient
from azure.ai.inference.models import UserMessage
from azure.core.credentials import AzureKeyCredential

# CONFIGURATION
# ---------------------------------------------------------
# Ensure your local server is running!
# If using a strict OpenVINO runner/Ollama, the endpoint often needs '/v1'
ENDPOINT = "http://localhost:5272/v1" 
MODEL_NAME = "phi-4-mini-instruct-openvino-gpu:2"
# ---------------------------------------------------------

def run_benchmark():
    # 1. Initialize the Foundry Client
    # We use a dummy key because local servers (usually) don't check it.
    client = ChatCompletionsClient(
        endpoint=ENDPOINT,
        credential=AzureKeyCredential("dummy-key-for-local")
    )

    print(f"--- Benchmarking with Azure AI Foundry SDK ---")
    print(f"Target: {MODEL_NAME}")
    print("Sending request...")

    prompt = "Write a short poem about a futuristic laptop capable of thinking."

    start_time = time.perf_counter()
    first_token_time = None
    token_count = 0

    try:
        # 2. Create the Stream
        # Note the syntax difference: 'complete' instead of 'chat.completions.create'
        stream = client.complete(
            messages=[UserMessage(content=prompt)],
            model=MODEL_NAME,
            stream=True,
            max_tokens=200,
            temperature=0.7
        )

        print("\n[Response Start]\n")

        # 3. Process the Stream
        for chunk in stream:
            # Azure SDK structure: chunk.choices[0].delta.content
            if chunk.choices and chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                
                # Capture TTFT (Time to First Token)
                if first_token_time is None:
                    first_token_time = time.perf_counter()
                
                print(content, end="", flush=True)
                token_count += 1

        end_time = time.perf_counter()
        print("\n\n[Response End]\n")

        # 4. Calculate Metrics
        total_duration = end_time - start_time
        ttft = first_token_time - start_time if first_token_time else 0
        generation_time = end_time - first_token_time if first_token_time else 0
        tps = token_count / generation_time if generation_time > 0 else 0

        print("-" * 35)
        print(f"📊 FOUNDRY SDK RESULTS")
        print("-" * 35)
        print(f"Total Tokens Rx  : {token_count}")
        print(f"Time to 1st Token: {ttft:.4f} s (Latency)")
        print(f"Generation Speed : {tps:.2f} tokens/s (Throughput)")
        print("-" * 35)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print(f"Tip: Ensure the endpoint '{ENDPOINT}' is reachable.")

if __name__ == "__main__":
    run_benchmark()