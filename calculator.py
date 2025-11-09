def evaluate_expression(expression: str):
    
    expr = expression.strip()
    result = eval(expr)
    return result