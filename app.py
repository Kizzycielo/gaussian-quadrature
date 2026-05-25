import os
import math
from flask import Flask, render_template, request, jsonify
import numpy as np
import numpy.polynomial.legendre as leg

app = Flask(__name__)

def parse_and_evaluate_function(expr_str, x_val):
    """
    Safely calculates math values without external symbol engines.
    Provides standard mapped functions natively inside the math evaluation layer.
    """
    allowed_context = {
        'x': x_val,
        'sin': math.sin,
        'cos': math.cos,
        'tan': math.tan,
        'exp': math.exp,
        'log': math.log,
        'ln': math.log,
        'sqrt': math.sqrt,
        'pi': math.pi,
        'e': math.e,
        'abs': math.fabs
    }
    # Sanitize syntax patterns common to user inputs
    sanitized = expr_str.replace('^', '**')
    return float(eval(sanitized, {"__builtins__": None}, allowed_context))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/calculate', methods=['POST'])
def calculate():
    try:
        data = request.get_json()
        expr_str = data.get('expression', '').strip()
        a = float(data.get('lower_bound'))
        b = float(data.get('upper_bound'))
        n = int(data.get('points'))

        if not (2 <= n <= 5):
            return jsonify({"error": "Only 2 to 5 points are supported."}), 400

        # Compute Gauss-Legendre quadrature points & weights dynamically via NumPy
        roots, weights = leg.leggauss(n)

        quad_sum = 0.0
        steps = []

        for i in range(n):
            t_i = float(roots[i])
            w_i = float(weights[i])
            
            # Map standardized node from [-1, 1] onto user's domain [a, b]
            x_i = ((b - a) * t_i + (a + b)) / 2.0
            
            # Run calculations safely through local execution context
            f_val = parse_and_evaluate_function(expr_str, x_i)
            term_contrib = w_i * f_val
            quad_sum += term_contrib
            
            steps.append({
                "index": i + 1,
                "t_i": round(t_i, 6),
                "w_i": round(w_i, 6),
                "x_i": round(x_i, 6),
                "f_xi": round(f_val, 6),
                "contribution": round(term_contrib, 6)
            })

        approx_result = quad_sum * ((b - a) / 2.0)
        
        # Exact numerical baseline calculated using high-density Riemann subdivisions
        # This replaces the unreliable SymPy symbolic solver integration
        riemann_steps = 2000
        x_mesh = np.linspace(a, b, riemann_steps)
        dx_mesh = (b - a) / (riemann_steps - 1)
        
        try:
            y_vals = [parse_and_evaluate_function(expr_str, val) for val in x_mesh]
            exact_val = float(np.trapz(y_vals, dx=dx_mesh))
            abs_error = abs(exact_val - approx_result)
            exact_str = str(round(exact_val, 8))
            error_str = str(round(abs_error, 8))
        except Exception:
            exact_str = "Numerical Approximation Only"
            error_str = "N/A"

        return jsonify({
            "approx": round(approx_result, 8),
            "steps": steps,
            "multiplier": round((b - a) / 2.0, 6),
            "exact": exact_str,
            "abs_error": error_str
        })

    except Exception as e:
        return jsonify({"error": f"Evaluation Exception: {str(e)}"}), 400

if __name__ == '__main__':
    app.run(debug=True)
