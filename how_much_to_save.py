from sys import exit

if __name__ == "__main__":
    print("This script is being run directly.")
    nominal_amnt = float(input("Nominal amount: "))
    nominal_rate = float(input("Nominal rate: "))
    nominal_spending = float(input("Nominal spending: "))
    n_yrs = int(input("No. of years: "))
    if not type(n_yrs) == int or n_yrs < 0:
        print("Please enter a valid number of years.")
        exit(1)

    print("Nominal amount: ", nominal_amnt)
    print("Nominal rate: ", nominal_rate)
    print("Nominal spending: ", nominal_spending)
    print("No. of years: ", n_yrs)

    nominal_amnt_after = nominal_amnt - nominal_spending
    for t in range(1, n_yrs + 1):
        nominal_amnt_after = nominal_amnt_after * (1 + nominal_rate) - nominal_spending
    
    print("Year ", t + 1, ": ", nominal_amnt_after)
    exit(0)
    