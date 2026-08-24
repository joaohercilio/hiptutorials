#ifndef MRLBM_CONFIG_HPP_
#define MRLBM_CONFIG_HPP_

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

class Config
{
public:
    Config(int argc, char **argv)
    {
        caseRoot_ = ".";
        std::string dictPath = "case.dict";

        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "-dict" && i + 1 < argc) {
                dictPath = argv[++i];
                caseRoot_ = std::filesystem::path(dictPath).parent_path();
                if (caseRoot_.empty()) caseRoot_ = ".";
            }
        }

        load(dictPath);
    }

    template<class T>
    [[nodiscard]] T get(const std::string &key) const
    {
        const auto it = values_.find(key);
        if (it == values_.end())
            throw std::runtime_error("Config: missing key '" + key + "'");

        std::istringstream in(it->second);
        T value{};
        if (!(in >> value))
            throw std::runtime_error("Config: cannot parse key '" + key + "' from value '" +
                                     it->second + "'");
        return value;
    }

    template<class T>
    [[nodiscard]] T getOr(const std::string &key, T fallback) const
    {
        return values_.contains(key) ? get<T>(key) : fallback;
    }

    [[nodiscard]] bool has(const std::string &key) const { return values_.contains(key); }

    [[nodiscard]] std::filesystem::path caseRoot() const { return caseRoot_; }
    [[nodiscard]] std::filesystem::path outputDir() const { return caseRoot_ / "output"; }

private:
    void load(const std::string &path)
    {
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Config: cannot open dictionary '" + path +
                                     "'. Expected case.dict in the working directory, "
                                     "or pass -dict <path>.");

        std::string line;
        while (std::getline(file, line)) {
            if (const auto comment = line.find("//"); comment != std::string::npos)
                line = line.substr(0, comment);

            std::istringstream in(line);
            std::string key;
            if (!(in >> key)) continue;

            std::string value;
            std::getline(in, value);

            if (const auto semi = value.find(';'); semi != std::string::npos)
                value = value.substr(0, semi);

            const auto begin = value.find_first_not_of(" \t");
            const auto end = value.find_last_not_of(" \t");
            value = (begin == std::string::npos) ? std::string{}
                                                 : value.substr(begin, end - begin + 1);

            if (!value.empty()) values_[key] = value;
        }
    }

    std::filesystem::path caseRoot_;
    std::unordered_map<std::string, std::string> values_;
};

#endif
