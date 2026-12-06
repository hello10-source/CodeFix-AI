def calculate_cart_total(cart):
    total = 0

    for item in cart:
        price = item.get("price", 0)
        quantity = item.get("quantity", 0)

        if price < 0:
            continue

        if quantity < 0:
            continue

        total += price * quantity

    return total


cart = [
    {"name": "Laptop", "price": 50000, "quantity": 2},
    {"name": "Mouse", "price": 500, "quantity": 3},
    {"name": "Keyboard", "price": 1500, "quantity": 1}
]

print("Cart Total:", calculate_cart_total(cart))