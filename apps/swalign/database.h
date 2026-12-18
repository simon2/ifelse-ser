// Binary form of a sequence database, written by fasta2bin and read by sw_bench. Host code.
//   char     magic[8]                              "SWDB0001"
//   uint64   sequences, residues
//   uint32   length[sequences]
//   char     accession[sequences][kAccessionBytes]  NUL padded
//   uint8    code[residues]                         residue codes of blosum62.h, the sequences
//                                                   concatenated in the order of the source file
// Integers are in the byte order of the machine that wrote the file.
#pragma once
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr char kDatabaseMagic[8] = {'S', 'W', 'D', 'B', '0', '0', '0', '1'};
constexpr std::size_t kAccessionBytes = 16;

struct Database {
    std::vector<std::uint32_t> lengths;
    std::vector<std::array<char, kAccessionBytes>> accessions;
    std::vector<unsigned char> residues;

    std::string accession(std::size_t i) const {
        return std::string(accessions[i].data(), strnlen(accessions[i].data(), kAccessionBytes));
    }
};

inline void write_database(const std::string& path, const Database& db) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot write " + path);
    const std::uint64_t counts[2] = {db.lengths.size(), db.residues.size()};
    out.write(kDatabaseMagic, sizeof kDatabaseMagic);
    out.write(reinterpret_cast<const char*>(counts), sizeof counts);
    out.write(reinterpret_cast<const char*>(db.lengths.data()),
              static_cast<std::streamsize>(db.lengths.size() * sizeof(std::uint32_t)));
    out.write(reinterpret_cast<const char*>(db.accessions.data()),
              static_cast<std::streamsize>(db.accessions.size() * kAccessionBytes));
    out.write(reinterpret_cast<const char*>(db.residues.data()), static_cast<std::streamsize>(db.residues.size()));
    out.close();
    if (!out) throw std::runtime_error("Error while writing " + path);
}

inline Database read_database(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open database: " + path);
    char magic[sizeof kDatabaseMagic];
    std::uint64_t counts[2] = {};
    in.read(magic, sizeof magic);
    in.read(reinterpret_cast<char*>(counts), sizeof counts);
    if (!in || std::memcmp(magic, kDatabaseMagic, sizeof magic) != 0)
        throw std::runtime_error(path + " is not a database written by fasta2bin");
    Database db;
    db.lengths.resize(counts[0]);
    db.accessions.resize(counts[0]);
    db.residues.resize(counts[1]);
    in.read(reinterpret_cast<char*>(db.lengths.data()), static_cast<std::streamsize>(counts[0] * sizeof(std::uint32_t)));
    in.read(reinterpret_cast<char*>(db.accessions.data()), static_cast<std::streamsize>(counts[0] * kAccessionBytes));
    in.read(reinterpret_cast<char*>(db.residues.data()), static_cast<std::streamsize>(counts[1]));
    if (!in) throw std::runtime_error(path + " is truncated");
    std::uint64_t total = 0;
    for (const std::uint32_t length : db.lengths) total += length;
    if (total != counts[1]) throw std::runtime_error(path + ": the lengths do not add up to the residue count");
    return db;
}
