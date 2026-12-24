#!/usr/bin/env python
"""
Simple OpenAI CLI tool - codex command
使用: codex "your question"
或直接运行 codex 进入交互模式
"""
import sys
import os
from openai import OpenAI

def main():
    # 从环境变量读取API key
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable not set")
        print("Please set it: set OPENAI_API_KEY=your-api-key")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # 如果有命令行参数,直接回答
    if len(sys.argv) > 1:
        question = ' '.join(sys.argv[1:])
        print(f"\nQuestion: {question}\n")

        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": question}]
        )
        print(response.choices[0].message.content)
        return

    # 交互模式
    print("OpenAI Codex CLI (type 'exit' to quit)")
    print("-" * 50)

    conversation = []

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if user_input.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break

            if not user_input:
                continue

            conversation.append({"role": "user", "content": user_input})

            response = client.chat.completions.create(
                model="gpt-4",
                messages=conversation
            )

            assistant_message = response.choices[0].message.content
            conversation.append({"role": "assistant", "content": assistant_message})

            print(f"\nAssistant: {assistant_message}")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
