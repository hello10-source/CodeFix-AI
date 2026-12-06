class Book:
    def __init__(self, book_id, title, author):
        self.book_id = book_id
        self.title = title
        self.author = author
        self.is_available = True


class Library:
    def __init__(self):
        self.books = {}

    def return_book(self, book_id):
        if book_id not in self.books:
            return False
        book = self.books[book_id]
        if book.is_available:
            return False
        book.is_available = True
        return True

    def display_available_books(self):
        available_books = [
            book for book in self.books.values()
            if book.is_available
        ]
        for book in available_books:
            print(
                f"ID: {book.book_id}, "
                f"Title: {book.title}, "
                f"Author: {book.author}"
            )
        return available_books

    def get_book_by_id(self, book_id):
        if book_id in self.books:
            return self.books[book_id]
        return None

    def remove_book(self, book_id):
        if book_id not in self.books:
            return False
        book = self.books[book_id]
        if not book.is_available:
            return False
        del self.books[book_id]
        return True

    def get_all_books(self):
        return list(self.books.values())


# TESTING
library = Library()

library.books["B101"] = Book(
    "B101", "Python Programming", "John"
)

library.books["B102"] = Book(
    "B102", "Machine Learning", "Andrew"
)

# Borrow B101 for testing return_book
library.books["B101"].is_available = False

print("Return Book:", library.return_book("B101"))
print("Find Book:", library.get_book_by_id("B101").title)
print("All Books:", len(library.get_all_books()))
print("Available Books:", len(library.display_available_books()))
print("Remove Book:", library.remove_book("B102"))
print("Missing Book:", library.get_book_by_id("B999"))