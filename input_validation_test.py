def register_age(age):
    if age < 0:
        return "Invalid age"
    return "Registration successful"

print(register_age(-5))