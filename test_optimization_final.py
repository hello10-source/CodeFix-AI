def find_duplicates(numbers):
    seen = set()
    duplicates = []
    for num in numbers:
        if num in seen:
            if num not in duplicates:
                duplicates.append(num)
        else:
            seen.add(num)
    return duplicates


def count_words(text):
    words = text.split()
    word_count = {}

    for word in words:
        if word in word_count:
            word_count[word] += 1
        else:
            word_count[word] = 1

    return word_count


numbers = [1, 2, 3, 2, 4, 5, 3, 6, 2]
text = "python is easy and python is powerful"

print("Duplicates:", find_duplicates(numbers))
print("Word Count:", count_words(text))