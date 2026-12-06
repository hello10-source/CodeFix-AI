def calculate_average(numbers):
    if not numbers:
        return 0

    total = 0

    for number in numbers:
        total += number

    return total / len(numbers)


def find_student(students, student_id):
    for student in students:
        if "id" in student and student["id"] == student_id:
            return student["name"]

    return None


def apply_discount(price, discount):
    return price - (price * discount) / 100


numbers = [10, 20, 30, 40]

students = [
    {"id": 1, "name": "Alice"},
    {"name": "Bob"}
]

print("Average:", calculate_average(numbers))
print("Student:", find_student(students, 2))
print("Discounted Price:", apply_discount(1000, 20))