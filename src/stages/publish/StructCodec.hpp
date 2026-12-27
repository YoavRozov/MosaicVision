#pragma once

#include <boost/pfr.hpp>
#include <boost/pfr/core_name.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>

// Publishes any flat struct without per-type code, by listing its fields at compile time (Boost.PFR).
// Supported fields: bool, integers, float, double and std::array of those. The struct only has to name itself:
//
//   struct GamePiece { static constexpr std::string_view kTypeName = "GamePiece"; double x = 0; ... };
//
// The byte format is WPILib's "struct" format (fields in order, little-endian, no padding), so dashboards such
// as AdvantageScope can decode it from the schema alone.

namespace mosaic::publish {

    namespace detail {
        template <typename T>
        struct ArrayTraits {
            using Element = T;
            static constexpr std::size_t kCount = 0;  // 0 = not an array
        };
        template <typename T, std::size_t N>
        struct ArrayTraits<std::array<T, N>> {
            using Element = T;
            static constexpr std::size_t kCount = N;
        };

        template <typename T>
        constexpr std::string_view wpilib_type() {
            static_assert(std::is_arithmetic_v<T> && sizeof(T) <= 8,
                          "published structs may only contain built-in types and std::array of them");
            if constexpr (std::is_same_v<T, bool>) return "bool";
            else if constexpr (std::is_same_v<T, char>) return "char";
            else if constexpr (std::is_floating_point_v<T>) return sizeof(T) == 4 ? "float" : "double";
            else if constexpr (std::is_signed_v<T>)
                return sizeof(T) == 1 ? "int8" : sizeof(T) == 2 ? "int16" : sizeof(T) == 4 ? "int32" : "int64";
            else return sizeof(T) == 1 ? "uint8" : sizeof(T) == 2 ? "uint16" : sizeof(T) == 4 ? "uint32" : "uint64";
        }
    }  // namespace detail

    template <typename T>
    struct StructCodec {
        static_assert(std::is_aggregate_v<T>, "published types must be plain structs");
        static_assert(std::endian::native == std::endian::little);
        static_assert(sizeof(bool) == 1);

        // Encoded size of one struct, in bytes.
        static constexpr std::size_t kSize = []<std::size_t... I>(std::index_sequence<I...>) {
            return (sizeof(boost::pfr::tuple_element_t<I, T>) + ... + 0);  // std::array has no padding
        }(std::make_index_sequence<boost::pfr::tuple_size_v<T>>{});

        // For example "int32 tag_id;double x;double corners[8]"
        static std::string schema() {
            std::string out;
            boost::pfr::for_each_field_with_name(T{}, [&](std::string_view name, const auto& field) {
                using Array = detail::ArrayTraits<std::remove_cvref_t<decltype(field)>>;
                if (!out.empty()) out += ';';
                out += detail::wpilib_type<typename Array::Element>();
                out += ' ';
                out += name;
                if (Array::kCount != 0) out += '[' + std::to_string(Array::kCount) + ']';
            });
            return out;
        }

        // Writes exactly kSize bytes.
        static void encode(const T& value, std::uint8_t* out) {
            boost::pfr::for_each_field(value, [&](const auto& field) {
                std::memcpy(out, &field, sizeof(field));
                out += sizeof(field);
            });
        }

        // For example "tag_id=7 x=1.5"
        static void print(const T& value, std::ostream& out) {
            const char* separator = "";
            boost::pfr::for_each_field_with_name(value, [&](std::string_view name, const auto& field) {
                out << separator << name << '=';
                separator = " ";
                if constexpr (detail::ArrayTraits<std::remove_cvref_t<decltype(field)>>::kCount != 0) {
                    out << '[';
                    for (std::size_t i = 0; i < field.size(); ++i) out << (i ? " " : "") << +field[i];
                    out << ']';
                } else {
                    out << +field;  // + prints 8-bit integers as numbers
                }
            });
        }
    };

}  // namespace mosaic::publish
