import pickle


with open(
    "vector_db/metadata.pkl",
    "rb"
) as f:

    metadata = pickle.load(f)


print("Total metadata:", len(metadata))


for item in metadata[:5]:

    print("\n----------------")
    print(item)