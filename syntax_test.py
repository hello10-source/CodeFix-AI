def calculate_average(numbers):
    total = sum(numbers)
    average = total / len(numbers)
    return average

marks = [80, 90, 70, 85]
print(calculate_average(marks))