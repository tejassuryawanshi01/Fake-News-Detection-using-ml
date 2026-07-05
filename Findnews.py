import csv


def read_csv_file(file_name):
    """
    Reads a CSV file and returns a dictionary where the keys are the IDs and the values are the titles.

    Args:
        file_name (str): The name of the CSV file.

    Returns:
        dict: A dictionary where the keys are the IDs and the values are the titles.
    """
    data = {}
    try:
        with open(file_name, 'r', encoding='utf-8') as file:  # Specify encoding as 'utf-8'
            csv_reader = csv.reader(file)
            next(csv_reader)  # Skip the header row
            for row in csv_reader:
                data[row[0]] = row[1]
    except FileNotFoundError:
        print(f"The file '{file_name}' does not exist.")
    except Exception as e:
        print("An error occurred: ", str(e))
    return data


def main():
    file_name = 'train.csv'  # Name of the CSV file
    data = read_csv_file(file_name)

    if data:
        id = input("Enter the ID: ")
        if id in data:
            print("Title: ", data[id])
        else:
            print("ID not found.")
    else:
        print("No data found in the file.")


if __name__ == "__main__":
    main()
