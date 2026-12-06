class Student:
    def __init__(self, student_id, name, age, marks):
        self.student_id = student_id
        self.name = name
        self.age = age
        self.marks = marks

    def __str__(self):
        return f"ID: {self.student_id}, Name: {self.name}, Age: {self.age}, Marks: {self.marks}"


class StudentManagementSystem:
    def __init__(self):
        self.students = []

    def add_student(self, student_id, name, age, marks):
        # Check for duplicate ID
        for student in self.students:
            if student.student_id == student_id:
                return False, "Student ID already exists."
        
        # Validate name
        if not name or not name.strip():
            return False, "Name cannot be empty."
        
        # Validate age
        if not isinstance(age, int) or age < 1 or age > 100:
            return False, "Age must be between 1 and 100."
        
        # Validate marks
        if not isinstance(marks, (int, float)) or marks < 0 or marks > 100:
            return False, "Marks must be between 0 and 100."
        
        student = Student(student_id, name.strip(), age, marks)
        self.students.append(student)
        return True, "Student added successfully."

    def display_students(self):
        if not self.students:
            print("No students found.")
            return
        print("\n--- All Students ---")
        for student in self.students:
            print(student)
        print()

    def search_student(self, student_id):
        for student in self.students:
            if student.student_id == student_id:
                return student
        return None

    def calculate_average(self):
        if not self.students:
            return 0
        total_marks = sum(student.marks for student in self.students)
        return total_marks / len(self.students)

    def find_topper(self):
        if not self.students:
            return None
        return max(self.students, key=lambda s: s.marks)

    def update_marks(self, student_id, new_marks):
        if not isinstance(new_marks, (int, float)) or new_marks < 0 or new_marks > 100:
            return False, "Marks must be between 0 and 100."
        
        for student in self.students:
            if student.student_id == student_id:
                student.marks = new_marks
                return True, "Marks updated successfully."
        
        return False, "Student not found."

    def delete_student(self, student_id):
        for i, student in enumerate(self.students):
            if student.student_id == student_id:
                self.students.pop(i)
                return True, "Student deleted successfully."
        return False, "Student not found."

    def get_total_students(self):
        return len(self.students)


def main():
    sms = StudentManagementSystem()
    
    # Add sample student records
    sample_students = [
        (101, "Alice", 20, 85),
        (102, "Bob", 21, 92),
        (103, "Charlie", 19, 78),
        (104, "Diana", 22, 95),
        (105, "Edward", 20, 88)
    ]
    
    for sid, name, age, marks in sample_students:
        sms.add_student(sid, name, age, marks)
    
    while True:
        print("\n===== Student Management System =====")
        print("1. Add Student")
        print("2. Display Students")
        print("3. Search Student")
        print("4. Calculate Average")
        print("5. Find Topper")
        print("6. Update Marks")
        print("7. Delete Student")
        print("8. Display Total Students")
        print("9. Exit")
        
        choice = input("Enter your choice (1-9): ")
        
        if choice == "1":
            try:
                student_id = int(input("Enter Student ID: "))
                name = input("Enter Student Name: ")
                age = int(input("Enter Age: "))
                marks = float(input("Enter Marks: "))
                success, message = sms.add_student(student_id, name, age, marks)
                print(message)
            except ValueError:
                print("Invalid input. Please enter numeric values for ID, Age, and Marks.")
        
        elif choice == "2":
            sms.display_students()
        
        elif choice == "3":
            try:
                student_id = int(input("Enter Student ID to search: "))
                student = sms.search_student(student_id)
                if student:
                    print(f"Found: {student}")
                else:
                    print("Student not found.")
            except ValueError:
                print("Invalid input. Please enter a numeric ID.")
        
        elif choice == "4":
            avg = sms.calculate_average()
            if sms.get_total_students() == 0:
                print("No students to calculate average.")
            else:
                print(f"Average Marks: {avg:.2f}")
        
        elif choice == "5":
            topper = sms.find_topper()
            if topper:
                print(f"Topper: {topper}")
            else:
                print("No students found.")
        
        elif choice == "6":
            try:
                student_id = int(input("Enter Student ID to update: "))
                new_marks = float(input("Enter new marks: "))
                success, message = sms.update_marks(student_id, new_marks)
                print(message)
            except ValueError:
                print("Invalid input. Please enter numeric values.")
        
        elif choice == "7":
            try:
                student_id = int(input("Enter Student ID to delete: "))
                success, message = sms.delete_student(student_id)
                print(message)
            except ValueError:
                print("Invalid input. Please enter a numeric ID.")
        
        elif choice == "8":
            total = sms.get_total_students()
            print(f"Total Students: {total}")
        
        elif choice == "9":
            print("Exiting Student Management System. Goodbye!")
            break
        
        else:
            print("Invalid choice. Please enter a number between 1 and 9.")


if __name__ == "__main__":
    main()