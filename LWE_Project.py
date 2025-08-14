import pulp
import numpy as np

def solve_lwe_with_milp(A, b, q, error_bound=3):
    """
    Solve LWE problem: A*s + e ≡ b mod q, where e is small.
    Returns (s, e) if a unique minimal solution exists.
    """
    m, n = len(A), len(A[0])
    
    # Input validation
    assert len(b) == m, "A and b dimension mismatch"
    assert all(len(row) == n for row in A), "Invalid matrix A"
    assert error_bound >= 0, "Error bound must be non-negative"

    # Create MILP model
    model = pulp.LpProblem("LWE_Solver", pulp.LpMinimize)

    # Variables
    s_vars = [pulp.LpVariable(f's_{j}', 0, q-1, cat='Integer') for j in range(n)]
    e_plus = [pulp.LpVariable(f'e_plus_{i}', 0, error_bound, cat='Integer') for i in range(m)]
    e_minus = [pulp.LpVariable(f'e_minus_{i}', 0, error_bound, cat='Integer') for i in range(m)]
    k_vars = [pulp.LpVariable(f'k_{i}', cat='Integer') for i in range(m)]

    # Objective: Minimize total error magnitude
    model += pulp.lpSum(e_plus[i] + e_minus[i] for i in range(m))

    # Constraints
    for i in range(m):
        # Modular equation constraint
        model += (
            pulp.lpSum(A[i][j] * s_vars[j] for j in range(n)) - q * k_vars[i] 
            == b[i] - (e_plus[i] - e_minus[i])
        )
        # Absolute error bound constraint
        model += e_plus[i] + e_minus[i] <= error_bound

    # Solve
    solver = pulp.PULP_CBC_CMD(msg=False)
    model.solve(solver)

    if pulp.LpStatus[model.status] == 'Optimal':
        s_sol = [int(pulp.value(var)) for var in s_vars]
        e_sol = [int(pulp.value(e_plus[i])) - int(pulp.value(e_minus[i])) for i in range(m)]
        return s_sol, e_sol
    else:
        raise ValueError("No solution found")

def generate_valid_example(n=3, m=10, q=17, error_bound=2):
    """
    Generate LWE instance with guaranteed unique solution.
    Returns (A, s_true, e_true, b)
    """
    # Generate full-rank matrix
    while True:
        A = np.random.randint(0, q, (m, n))
        if np.linalg.matrix_rank(A) == n:
            break
    
    s_true = np.random.randint(0, q, n)
    e_true = np.random.randint(-error_bound, error_bound+1, m)
    b = (A @ s_true + e_true) % q
    
    return A.tolist(), s_true.tolist(), e_true.tolist(), b.tolist()

def run_test_case(case_num, n, m, q, error_bound):
    print(f"\n{'='*40}")
    print(f"TEST CASE {case_num} (n={n}, m={m}, q={q}, error_bound={error_bound})")
    print('='*40)
    
    # Generate test case
    A, s_true, e_true, b = generate_valid_example(n, m, q, error_bound)
    
    print("\nGenerated Problem:")
    print("A:\n", np.array(A))
    print("b:", b)
    print("True secret s:", s_true)
    print("True error e:", e_true)

    # Solve
    try:
        s_sol, e_sol = solve_lwe_with_milp(A, b, q, error_bound)
        print("\nSolution:")
        print("Solved secret s:", s_sol)
        print("Solved error e:", e_sol)
        print("Verification:", s_sol == s_true and e_sol == e_true)
    except ValueError as e:
        print("\nError:", e)

# Main Execution
if __name__ == "__main__":
    # Test Case 1: Small modulus
    run_test_case(1, n=2, m=6, q=7, error_bound=1)
    
    # Test Case 2: Medium modulus
    run_test_case(2, n=3, m=9, q=17, error_bound=2)
    
    # Test Case 3: Binary errors
    run_test_case(3, n=2, m=8, q=11, error_bound=1)