"""
Minimal example showing how to call GPT-5 with the OpenAI Python SDK.
Assumes an environment variable OPENAI_API_KEY is set with your API key.
"""

from openai import OpenAI


def main() -> None:
    client = OpenAI()  # API key is read from OPENAI_API_KEY

    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Say hi in one short sentence."},
        ],
    )

    # The text response from the model
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
