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


numbers = [10, 20, 30, 20, 40, 10, 50, 30, 60, 20]

result = find_duplicates(numbers)
print("Duplicates:", result)