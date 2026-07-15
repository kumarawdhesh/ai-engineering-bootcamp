from transformers import AutoTokenizer


def token_generator() -> None:
    text = True
    while text:
        text = input("Enter a sentence: ").strip()

        if not text:
            print("Please enter a non-empty sentence.")
            text = False
            
        if not text:
            continue
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        encoded = tokenizer(text)
        token_ids = encoded["input_ids"]

        print("\nOriginal text:")
        print(text)
        print("\nToken IDs:")
        print(token_ids)
        print("\nNumber of tokens:")
        print(len(token_ids))
        print("\nDecoded text:")
        print(tokenizer.decode(token_ids))
        


if __name__ == "__main__":
    token_generator()
