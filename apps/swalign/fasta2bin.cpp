// Converts a protein FASTA file (standard input) to the binary database of database.h and
// prints a summary of what was read.
//   gzip -dc uniprot_sprot.fasta.gz | ./fasta2bin sprot.swdb > sprot.swdb.txt
// The accession of a record is the text between the first two '|' of its header line
// (UniProt: >sp|P12345|NAME_SPECIES ...), or the first word if the line has no '|'.
#include <algorithm>
#include <cctype>
#include <iostream>
#include "blosum62.h"
#include "database.h"

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::cerr << "Usage: ./fasta2bin OUTPUT < input.fasta\n";
        return 2;
    }
    Database db;
    std::uint64_t letters[256] = {};
    std::uint64_t empty_records = 0;
    std::string line;
    bool open = false;
    std::uint32_t length = 0;
    std::array<char, kAccessionBytes> accession{};
    const auto close_record = [&] {
        if (!open) return;
        if (length == 0) {
            ++empty_records;
        } else {
            db.lengths.push_back(length);
            db.accessions.push_back(accession);
        }
        open = false;
    };
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0] == '>') {
            close_record();
            const std::size_t bar = line.find('|');
            std::string name;
            if (bar != std::string::npos) {
                const std::size_t end = line.find('|', bar + 1);
                name = line.substr(bar + 1, end == std::string::npos ? std::string::npos : end - bar - 1);
            } else {
                name = line.substr(1, line.find_first_of(" \t") - 1);
            }
            accession.fill('\0');
            std::copy_n(name.begin(), std::min(name.size(), kAccessionBytes - 1), accession.begin());
            open = true;
            length = 0;
            continue;
        }
        if (!open) throw std::runtime_error("sequence data before the first header line");
        for (const char c : line) {
            if (std::isspace(static_cast<unsigned char>(c))) continue;
            ++letters[static_cast<unsigned char>(c)];
            db.residues.push_back(residue_code(c));
            ++length;
        }
    }
    close_record();
    if (db.lengths.empty()) throw std::runtime_error("no sequences on standard input");
    write_database(argv[1], db);

    std::vector<std::uint32_t> sorted = db.lengths;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    std::cout << "sequences " << n << "\nresidues " << db.residues.size()
              << "\nshortest " << sorted.front() << "\nlongest " << sorted.back()
              << "\nmean_length " << static_cast<double>(db.residues.size()) / static_cast<double>(n)
              << "\nmedian_length " << (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0
              << "\nempty_records_skipped " << empty_records << "\nletters";
    std::uint64_t outside = 0;
    for (int c = 0; c < 256; ++c) {
        if (letters[c] == 0) continue;
        std::cout << ' ' << static_cast<char>(c) << ':' << letters[c];
        const char upper = static_cast<char>(std::toupper(c));
        if (std::find(kLetters, kLetters + kAlphabet, upper) == kLetters + kAlphabet) outside += letters[c];
    }
    std::cout << "\nresidues_coded_as_X_because_their_letter_has_no_matrix_row " << outside << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
