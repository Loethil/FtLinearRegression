from parse import parse_input, get_theta

def estimate_price(theta0, theta1, mileage):
    res = theta0 + (theta1 * mileage)
    if (res < 0):
        return (0)
    return res


def main():
    try:
        t0, t1 = get_theta()
        m_input = parse_input()
        print(estimate_price(t0, t1, m_input))
    except ValueError as v:
        print(f"Error : {v}")
    except SyntaxError as s:
        print(f"Error : {s}")
    except PermissionError as p:
        print(f"Error : {p}")


if ( __name__ == "__main__"):
    main()
