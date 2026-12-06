def calculate_discount(price, discount):
    discount_amount = price * (discount / 100)
    final_price = price - discount_amount
    return final_price

print(calculate_discount(1000, 10))