class Product:
    """Represents a product in the inventory."""

    def __init__(self, product_id, name, price, quantity):
        if price < 0:
            raise ValueError("Price cannot be negative.")
        if quantity < 0:
            raise ValueError("Quantity cannot be negative.")

        self.product_id = product_id
        self.name = name
        self.price = price
        self.quantity = quantity

    def __str__(self):
        return (
            f"Product(ID: {self.product_id}, Name: {self.name}, "
            f"Price: ${self.price:.2f}, Quantity: {self.quantity})"
        )


class Inventory:
    """Manages a collection of products."""

    def __init__(self):
        self.products = {}

    def add_product(self, product_id, name, price, quantity):
        if product_id in self.products:
            return False

        if not name.strip():
            raise ValueError("Product name cannot be empty.")

        product = Product(product_id, name, price, quantity)
        self.products[product_id] = product
        return True

    def remove_product(self, product_id):
        if product_id in self.products:
            del self.products[product_id]
            return True
        return False

    def update_stock(self, product_id, change):
        if product_id not in self.products:
            return False

        product = self.products[product_id]
        new_quantity = product.quantity + change

        if new_quantity < 0:
            return False

        product.quantity = new_quantity
        return True

    def search_product(self, product_id):
        return self.products.get(product_id)

    def display_products(self):
        if not self.products:
            print("Inventory is empty.")
        else:
            print("\nCurrent Inventory:")
            print("-" * 60)

            for product in self.products.values():
                print(product)

            print("-" * 60)

    def calculate_inventory_value(self):
        total_value = 0.0

        for product in self.products.values():
            total_value += product.price * product.quantity

        return total_value


def main():
    inventory = Inventory()

    # Sample products
    inventory.add_product(1, "Laptop", 999.99, 10)
    inventory.add_product(2, "Mouse", 29.99, 50)
    inventory.add_product(3, "Keyboard", 79.99, 30)
    inventory.add_product(4, "Monitor", 249.99, 15)
    inventory.add_product(5, "USB Cable", 9.99, 100)

    print("Welcome to the Inventory Management System!")
    print("Sample products have been loaded.")

    while True:
        print("\n===== INVENTORY MANAGEMENT SYSTEM =====")
        print("1. Display all products")
        print("2. Add a new product")
        print("3. Remove a product")
        print("4. Update product stock")
        print("5. Search for a product")
        print("6. Calculate total inventory value")
        print("7. Exit")

        choice = input("Enter your choice (1-7): ").strip()

        try:
            if choice == "1":
                inventory.display_products()

            elif choice == "2":
                product_id = int(input("Enter product ID: "))
                name = input("Enter product name: ").strip()
                price = float(input("Enter product price: "))
                quantity = int(input("Enter product quantity: "))

                if inventory.add_product(
                    product_id, name, price, quantity
                ):
                    print("Product added successfully.")
                else:
                    print("Product ID already exists.")

            elif choice == "3":
                product_id = int(input("Enter product ID to remove: "))

                if inventory.remove_product(product_id):
                    print("Product removed successfully.")
                else:
                    print("Product not found.")

            elif choice == "4":
                product_id = int(input("Enter product ID: "))
                change = int(input("Enter stock change: "))

                if inventory.update_stock(product_id, change):
                    product = inventory.search_product(product_id)
                    print(f"Updated stock: {product.quantity}")
                else:
                    print("Update failed. Check product ID and quantity.")

            elif choice == "5":
                product_id = int(input("Enter product ID to search: "))
                product = inventory.search_product(product_id)

                if product:
                    print(product)
                else:
                    print("Product not found.")

            elif choice == "6":
                value = inventory.calculate_inventory_value()
                print(f"Total inventory value: ${value:.2f}")

            elif choice == "7":
                print("Exiting Inventory Management System.")
                break

            else:
                print("Invalid choice. Enter a number between 1 and 7.")

        except ValueError as error:
            print(f"Invalid input: {error}")


if __name__ == "__main__":
    main()