#include <cstddef>
#include <cstdint>
#include <utility>
#include "_gen_he_fhe.hpp"

using namespace std;
using namespace seal;

void fhe(const unordered_map<string, Ciphertext> &encrypted_inputs,
const unordered_map<string, Plaintext> &encoded_inputs,
unordered_map<string, Ciphertext> &encrypted_outputs,
unordered_map<string, Plaintext> &encoded_outputs,
const BatchEncoder &encoder,
const Encryptor &encryptor,
const Evaluator &evaluator,
const RelinKeys &relin_keys,
const GaloisKeys &galois_keys)
{
Ciphertext c21 = encrypted_inputs.at("c0");
Ciphertext c20 = encrypted_inputs.at("c0");
evaluator.rotate_rows(c20, 4, galois_keys, c21);
evaluator.multiply(c20, c21, c20);
evaluator.relinearize(c20, relin_keys, c20);
evaluator.rotate_rows(c20, 2, galois_keys, c21);
evaluator.add(c20, c21, c20);
evaluator.rotate_rows(c20, 1, galois_keys, c21);
evaluator.add(c20, c21, c20);
encrypted_outputs.emplace("c14", move(c20));
}

vector<int> get_rotation_steps_fhe(){
return vector<int>{4, 2, 1};
}

