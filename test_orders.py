def process_orders(inventory, orders):
    total = 0
    messages = []

    for product, quantity in orders:

        if product not in inventory:
            messages.append("Product not found")
            continue

        item = inventory[product]

        if quantity <= 0:
            messages.append("Invalid quantity")
            continue

        if quantity > item["stock"]:
            messages.append("Insufficient stock")
            continue

        item["stock"] -= quantity

        total += item["price"] * quantity

        messages.append("Order processed")

    return total, inventory, messages
def process_orders(inventory, orders):
    total = 0
    messages = []

    for product, quantity in orders:
        if product not in inventory:
            messages.append("Product not found")
            continue

        item = inventory[product]

        if quantity <= 0:
            messages.append("Invalid quantity")
            continue

        if quantity > item["stock"]:
            messages.append("Insufficient stock")
            continue

        item["stock"] -= quantity
        total += item["price"] * quantity
        messages.append("Order processed")

    return total, inventory, messages


# TESTING CODE
inventory = {
    "Apple": {"price": 10, "stock": 5},
    "Banana": {"price": 5, "stock": 2}
}

orders = [
    ("Apple", 2),
    ("Banana", 5),
    ("Orange", 1),
    ("Apple", 0),
    ("Banana", 1)
]

total, updated_inventory, messages = process_orders(inventory, orders)

print("Total:", total)
print("Updated Inventory:", updated_inventory)
print("Messages:", messages)