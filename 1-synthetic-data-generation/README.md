**Model chosen: GPT-OSS-120b via Groq API**

## Workflow
For every type of text:
1. Generate user prompt by sampling topic from topic pool to ensure content diversity
2. Send a request to Groq API using the system prompt and generated user prompt
3. Parse the model response to extract only the JSON data
4. Save a checkpoint to record the current generation progress
5. Store the generated data in a JSON file

## Design Features
There are 5 main point:
1. **Checkpoint**: every successful batch is immediately saved to disk. If the program stops in the middle (for example due to internet issues, Ctrl+C, etc), it can be runned again and it will continue from the last saved data
2. **Batching**: instead of sending 1 request for 1 data item, the code requests 5 item, at one in a single request
3. **Exponential backoff**: when the program hits an error like 429 (rate limit), it will waits and then tries again with a longer delay each time it fails. A small random delay (jitter) is also added so that multiple retries do not happen at exactly the same time
4. **Request delay**: even after a successful batch, the program waits about 2.5 seconds before sending the next request to avoid hitting the rate limit too quickly
5. **Flexible JSON parsing**: sometimes the model adds extra text before or after the JSON output. The code serches for the `[]` character and extracts only the JSON part inside them.

## How to run the program
1. Install dependencies:<br>
```pip install requests tqdm python-dotenv```

2. Run in folder '1-synthetic-data-generation':
```python synthetic_data_gen.py```