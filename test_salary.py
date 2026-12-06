def calculate_employee_salary(employees):
    results = []

    for employee in employees:
        # Validate that employee is a dictionary
        if not isinstance(employee, dict):
            print("Invalid employee record")
            continue

        # Validate missing dictionary keys
        required_keys = {"name", "salary", "bonus", "tax_rate"}
        if not required_keys.issubset(employee.keys()):
            print("Missing required keys in employee record")
            continue

        name = employee["name"]
        salary = employee["salary"]
        bonus = employee["bonus"]
        tax_rate = employee["tax_rate"]

        # Validate salary is numeric
        if not isinstance(salary, (int, float)):
            print("Invalid salary type")
            continue

        # Validate bonus is numeric
        if not isinstance(bonus, (int, float)):
            print("Invalid bonus type")
            continue

        # Validate tax_rate is numeric
        if not isinstance(tax_rate, (int, float)):
            print("Invalid tax_rate type")
            continue

        # Reject negative salaries
        if salary < 0:
            print("Invalid salary")
            continue

        # Treat negative bonuses as zero
        if bonus < 0:
            bonus = 0

        # Validate tax rates between 0 and 1
        if tax_rate < 0 or tax_rate > 1:
            print("Invalid tax rate")
            continue

        # Calculate taxable income as salary + bonus
        taxable_income = salary + bonus

        # Calculate tax as taxable income multiplied by tax_rate
        tax = taxable_income * tax_rate

        # Calculate final salary as taxable income minus tax
        final_salary = taxable_income - tax

        results.append({
            "name": name,
            "final_salary": final_salary
        })

    return results


employees = [
    {"name": "Alice", "salary": 50000, "bonus": 5000, "tax_rate": 0.10},
    {"name": "Bob", "salary": -30000, "bonus": 2000, "tax_rate": 0.10},
    {"name": "Charlie", "salary": 40000, "bonus": -1000, "tax_rate": 0.20},
    {"name": "David", "salary": 60000, "bonus": 5000, "tax_rate": 0.15}
]

print(calculate_employee_salary(employees))