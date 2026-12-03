#include "board/position.hpp"

#include <cctype>
#include <charconv>
#include <sstream>

#include "board/movegen.hpp"
#include "board/zobrist.hpp"

namespace shogi {

namespace {

std::optional<Piece> char_to_piece(char ch, bool promoted) noexcept {
    const bool is_upper = (ch >= 'A' && ch <= 'Z');
    const bool is_lower = (ch >= 'a' && ch <= 'z');
    if (!is_upper && !is_lower) {
        return std::nullopt;
    }
    const Color c = is_upper ? Color::Black : Color::White;
    const char up = is_upper ? ch : static_cast<char>(ch - 'a' + 'A');

    PieceType pt = PieceType::None;
    switch (up) {
        case 'P': pt = PieceType::Pawn; break;
        case 'L': pt = PieceType::Lance; break;
        case 'N': pt = PieceType::Knight; break;
        case 'S': pt = PieceType::Silver; break;
        case 'G': pt = PieceType::Gold; break;
        case 'B': pt = PieceType::Bishop; break;
        case 'R': pt = PieceType::Rook; break;
        case 'K': pt = PieceType::King; break;
        default: return std::nullopt;
    }
    if (promoted) {
        if (!can_promote(pt)) {
            return std::nullopt;
        }
        pt = promote_piece_type(pt);
    }
    return make_piece(c, pt);
}

std::string piece_to_sfen(Piece p) {
    if (p == Piece::None) {
        return "";
    }
    const Color c = piece_color(p);
    const PieceType pt = piece_type(p);
    const bool prom = is_promoted(pt);
    const PieceType base = unpromote_piece_type(pt);

    char ch = '?';
    switch (base) {
        case PieceType::Pawn:   ch = 'P'; break;
        case PieceType::Lance:  ch = 'L'; break;
        case PieceType::Knight: ch = 'N'; break;
        case PieceType::Silver: ch = 'S'; break;
        case PieceType::Gold:   ch = 'G'; break;
        case PieceType::Bishop: ch = 'B'; break;
        case PieceType::Rook:   ch = 'R'; break;
        case PieceType::King:   ch = 'K'; break;
        default:                ch = '?'; break;
    }
    if (c == Color::White) {
        ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (prom) {
        return std::string("+") + ch;
    }
    return std::string(1, ch);
}

std::optional<std::pair<Color, HandPiece>> char_to_hand(char ch) noexcept {
    const bool is_upper = (ch >= 'A' && ch <= 'Z');
    const bool is_lower = (ch >= 'a' && ch <= 'z');
    if (!is_upper && !is_lower) {
        return std::nullopt;
    }
    const Color c = is_upper ? Color::Black : Color::White;
    const char up = is_upper ? ch : static_cast<char>(ch - 'a' + 'A');

    switch (up) {
        case 'P': return std::make_pair(c, HandPiece::Pawn);
        case 'L': return std::make_pair(c, HandPiece::Lance);
        case 'N': return std::make_pair(c, HandPiece::Knight);
        case 'S': return std::make_pair(c, HandPiece::Silver);
        case 'G': return std::make_pair(c, HandPiece::Gold);
        case 'B': return std::make_pair(c, HandPiece::Bishop);
        case 'R': return std::make_pair(c, HandPiece::Rook);
        default:  return std::nullopt;
    }
}

} // namespace

Position::Position(EmptyTag) noexcept {
    clear();
}

Position::Position() {
    history_.reserve(512);
    set_startpos();
}

void Position::clear() noexcept {
    board_.fill(Piece::None);
    color_bb_.fill(Bitboard{});
    type_bb_.fill(Bitboard{});
    for (auto& h : hand_) {
        h.fill(0);
    }
    king_sq_.fill(kSquareNone);
    side_to_move_ = Color::Black;
    ply_ = 1;
    hash_ = 0;
    history_.clear();
}

void Position::put_piece(Square sq, Piece p) noexcept {
    const auto s = static_cast<std::size_t>(sq);
    const Color c = piece_color(p);
    const PieceType pt = piece_type(p);
    const Bitboard bb = square_bb(sq);

    board_[s] = p;
    color_bb_[color_index(c)] |= bb;
    type_bb_[piece_type_index(pt)] |= bb;
    if (pt == PieceType::King) {
        king_sq_[color_index(c)] = sq;
    }
    hash_ ^= zobrist().piece[color_index(c)][piece_type_index(pt)][s];
}

void Position::remove_piece(Square sq) noexcept {
    const auto s = static_cast<std::size_t>(sq);
    const Piece p = board_[s];
    if (p == Piece::None) {
        return;
    }
    const Color c = piece_color(p);
    const PieceType pt = piece_type(p);
    const Bitboard bb = square_bb(sq);

    board_[s] = Piece::None;
    color_bb_[color_index(c)] ^= bb;
    type_bb_[piece_type_index(pt)] ^= bb;
    if (pt == PieceType::King) {
        king_sq_[color_index(c)] = kSquareNone;
    }
    hash_ ^= zobrist().piece[color_index(c)][piece_type_index(pt)][s];
}

void Position::set_startpos() {
    set_sfen(kStartposSfen);
}

bool Position::set_sfen(std::string_view sfen) {
    // Split into whitespace-separated tokens: board, side, hands, [ply]
    std::vector<std::string_view> tokens;
    std::size_t pos = 0;
    while (pos < sfen.size()) {
        while (pos < sfen.size() && std::isspace(static_cast<unsigned char>(sfen[pos]))) {
            ++pos;
        }
        if (pos >= sfen.size()) break;
        const std::size_t start = pos;
        while (pos < sfen.size() && !std::isspace(static_cast<unsigned char>(sfen[pos]))) {
            ++pos;
        }
        tokens.push_back(sfen.substr(start, pos - start));
    }

    if (tokens.size() < 3 || tokens.size() > 4) {
        return false;
    }

    Position tmp(EmptyTag{});
    tmp.history_.reserve(512);

    // 1. Parse board
    const std::string_view board_str = tokens[0];
    int rank = 0;
    int col = 0;
    bool next_promoted = false;

    for (std::size_t i = 0; i < board_str.size(); ++i) {
        const char ch = board_str[i];
        if (ch == '/') {
            if (col != kBoardSize || next_promoted) {
                return false;
            }
            ++rank;
            col = 0;
            if (rank >= kBoardSize) {
                return false;
            }
        } else if (ch >= '1' && ch <= '9') {
            if (next_promoted) {
                return false;
            }
            col += (ch - '0');
            if (col > kBoardSize) {
                return false;
            }
        } else if (ch == '+') {
            if (next_promoted) {
                return false;
            }
            next_promoted = true;
        } else {
            if (col >= kBoardSize) {
                return false;
            }
            const auto piece = char_to_piece(ch, next_promoted);
            if (!piece.has_value()) {
                return false;
            }
            tmp.put_piece(square_from_col_rank(col, rank), *piece);
            ++col;
            next_promoted = false;
        }
    }

    if (rank != kBoardSize - 1 || col != kBoardSize || next_promoted) {
        return false;
    }

    // 2. Parse side to move
    if (tokens[1] == "b") {
        tmp.side_to_move_ = Color::Black;
    } else if (tokens[1] == "w") {
        tmp.side_to_move_ = Color::White;
    } else {
        return false;
    }

    // 3. Parse hands
    const std::string_view hand_str = tokens[2];
    if (hand_str != "-") {
        int count = 0;
        for (std::size_t i = 0; i < hand_str.size(); ++i) {
            const char ch = hand_str[i];
            if (ch >= '0' && ch <= '9') {
                count = count * 10 + (ch - '0');
                if (count >= static_cast<int>(kMaxHandCount)) {
                    return false;
                }
            } else {
                const auto parsed = char_to_hand(ch);
                if (!parsed.has_value()) {
                    return false;
                }
                const int add = (count == 0) ? 1 : count;
                const auto ci = color_index(parsed->first);
                const auto hi = hand_piece_index(parsed->second);
                const int total = static_cast<int>(tmp.hand_[ci][hi]) + add;
                if (total >= static_cast<int>(kMaxHandCount)) {
                    return false;
                }
                tmp.hand_[ci][hi] = static_cast<uint8_t>(total);
                count = 0;
            }
        }
        if (count != 0) {
            return false;
        }
    }

    // 4. Parse ply (optional)
    if (tokens.size() == 4) {
        int parsed_ply = 0;
        const auto [ptr, ec] = std::from_chars(
            tokens[3].data(), tokens[3].data() + tokens[3].size(), parsed_ply
        );
        if (ec != std::errc{} || ptr != tokens[3].data() + tokens[3].size() || parsed_ply < 1) {
            return false;
        }
        tmp.ply_ = parsed_ply;
    } else {
        tmp.ply_ = 1;
    }

    tmp.hash_ = tmp.compute_hash();
    tmp.history_.push_back({tmp.hash_, tmp.in_check(tmp.side_to_move_)});

    *this = std::move(tmp);
    return true;
}

std::string Position::to_sfen() const {
    std::string s;
    s.reserve(96);

    // 1. Board
    for (int rank = 0; rank < kBoardSize; ++rank) {
        int empty = 0;
        for (int col = 0; col < kBoardSize; ++col) {
            const Piece p = board_[static_cast<std::size_t>(square_from_col_rank(col, rank))];
            if (p == Piece::None) {
                ++empty;
            } else {
                if (empty > 0) {
                    s.push_back(static_cast<char>('0' + empty));
                    empty = 0;
                }
                s += piece_to_sfen(p);
            }
        }
        if (empty > 0) {
            s.push_back(static_cast<char>('0' + empty));
        }
        if (rank < kBoardSize - 1) {
            s.push_back('/');
        }
    }

    // 2. Side to move
    s += (side_to_move_ == Color::Black) ? " b " : " w ";

    // 3. Hands (standard SFEN order: R B G S N L P, then r b g s n l p)
    constexpr std::array<HandPiece, kHandPieceCount> kHandOrder = {
        HandPiece::Rook, HandPiece::Bishop, HandPiece::Gold,
        HandPiece::Silver, HandPiece::Knight, HandPiece::Lance, HandPiece::Pawn
    };
    constexpr std::array<char, kHandPieceCount> kBlackChars = {'R', 'B', 'G', 'S', 'N', 'L', 'P'};
    constexpr std::array<char, kHandPieceCount> kWhiteChars = {'r', 'b', 'g', 's', 'n', 'l', 'p'};

    std::string hand_str;
    for (std::size_t i = 0; i < kHandPieceCount; ++i) {
        const uint8_t cnt = hand_[color_index(Color::Black)][hand_piece_index(kHandOrder[i])];
        if (cnt > 1) {
            hand_str += std::to_string(cnt);
        }
        if (cnt > 0) {
            hand_str.push_back(kBlackChars[i]);
        }
    }
    for (std::size_t i = 0; i < kHandPieceCount; ++i) {
        const uint8_t cnt = hand_[color_index(Color::White)][hand_piece_index(kHandOrder[i])];
        if (cnt > 1) {
            hand_str += std::to_string(cnt);
        }
        if (cnt > 0) {
            hand_str.push_back(kWhiteChars[i]);
        }
    }
    s += hand_str.empty() ? "-" : hand_str;

    // 4. Ply
    s.push_back(' ');
    s += std::to_string(ply_);
    return s;
}

uint64_t Position::compute_hash() const noexcept {
    const auto& z = zobrist();
    uint64_t h = 0;

    for (Square sq = 0; sq < kNumSquares; ++sq) {
        const Piece p = board_[static_cast<std::size_t>(sq)];
        if (p != Piece::None) {
            h ^= z.piece[color_index(piece_color(p))][piece_type_index(piece_type(p))]
                        [static_cast<std::size_t>(sq)];
        }
    }
    for (std::size_t c = 0; c < kColorCount; ++c) {
        for (std::size_t hp = 0; hp < kHandPieceCount; ++hp) {
            h ^= z.hand[c][hp][hand_[c][hp]];
        }
    }
    if (side_to_move_ == Color::White) {
        h ^= z.side_white;
    }
    return h;
}

Bitboard Position::attackers_to(Square sq, Color by, Bitboard occ) const noexcept {
    const Color opp = ~by;
    const Bitboard by_bb = color_bb_[color_index(by)];
    const Bitboard golds = gold_movers(by);
    const Bitboard bishops_horses = by_bb & (type_bb_[piece_type_index(PieceType::Bishop)] |
                                             type_bb_[piece_type_index(PieceType::Horse)]);
    const Bitboard rooks_dragons = by_bb & (type_bb_[piece_type_index(PieceType::Rook)] |
                                            type_bb_[piece_type_index(PieceType::Dragon)]);
    const Bitboard king_hd = by_bb & (type_bb_[piece_type_index(PieceType::King)] |
                                      type_bb_[piece_type_index(PieceType::Horse)] |
                                      type_bb_[piece_type_index(PieceType::Dragon)]);

    Bitboard res = (pawn_attacks(opp, sq) & by_bb & type_bb_[piece_type_index(PieceType::Pawn)]) |
                   (knight_attacks(opp, sq) & by_bb & type_bb_[piece_type_index(PieceType::Knight)]) |
                   (silver_attacks(opp, sq) & by_bb & type_bb_[piece_type_index(PieceType::Silver)]) |
                   (gold_attacks(opp, sq) & golds) |
                   (king_attacks(sq) & king_hd);

    const Bitboard lances = by_bb & type_bb_[piece_type_index(PieceType::Lance)];
    if (lances.any()) {
        res |= lance_attacks(opp, sq, occ) & lances;
    }
    if (bishops_horses.any()) {
        res |= bishop_attacks(sq, occ) & bishops_horses;
    }
    if (rooks_dragons.any()) {
        res |= rook_attacks(sq, occ) & rooks_dragons;
    }
    return res;
}

bool Position::in_check(Color c) const noexcept {
    const Square ksq = king_sq_[color_index(c)];
    if (ksq == kSquareNone) {
        return false;
    }
    return is_attacked(ksq, ~c);
}

Bitboard Position::checkers() const noexcept {
    const Square ksq = king_sq_[color_index(side_to_move_)];
    if (ksq == kSquareNone) {
        return Bitboard{};
    }
    return attackers_to(ksq, ~side_to_move_);
}

Bitboard Position::pinned_pieces(Color c) const noexcept {
    const Square ksq = king_sq_[color_index(c)];
    if (ksq == kSquareNone) {
        return Bitboard{};
    }

    const Color them = ~c;
    const Bitboard us_bb = color_bb_[color_index(c)];
    const Bitboard them_bb = color_bb_[color_index(them)];
    const Bitboard occ = pieces();
    const Bitboard empty{};

    Bitboard snipers =
        (rook_attacks(ksq, empty) & them_bb &
         (type_bb_[piece_type_index(PieceType::Rook)] | type_bb_[piece_type_index(PieceType::Dragon)])) |
        (bishop_attacks(ksq, empty) & them_bb &
         (type_bb_[piece_type_index(PieceType::Bishop)] | type_bb_[piece_type_index(PieceType::Horse)])) |
        (lance_attacks(c, ksq, empty) & them_bb & type_bb_[piece_type_index(PieceType::Lance)]);

    Bitboard pinned{};
    while (snipers.any()) {
        const Square sniper_sq = snipers.pop_lsb();
        const Bitboard between = between_bb(ksq, sniper_sq) & occ;
        if (between.any() && !between.more_than_one() && (between & us_bb).any()) {
            pinned |= between;
        }
    }
    return pinned;
}

void Position::do_move(Move m, UndoState& undo) {
    undo.captured_piece = Piece::None;
    undo.prev_hash = hash_;
    undo.prev_ply = ply_;

    const Color us = side_to_move_;
    const Color them = ~us;
    const auto ci = color_index(us);
    const auto& z = zobrist();

    if (m.is_drop()) {
        const HandPiece hp = m.drop_piece();
        const auto hi = hand_piece_index(hp);
        const Square to = m.to();

        const uint8_t old_cnt = hand_[ci][hi];
        const uint8_t new_cnt = static_cast<uint8_t>(old_cnt - 1);
        hand_[ci][hi] = new_cnt;
        hash_ ^= z.hand[ci][hi][old_cnt];
        hash_ ^= z.hand[ci][hi][new_cnt];

        put_piece(to, make_piece(us, hand_to_piece_type(hp)));
    } else {
        const Square from = m.from();
        const Square to = m.to();
        const Piece moved = board_[static_cast<std::size_t>(from)];
        const Piece captured = board_[static_cast<std::size_t>(to)];

        undo.captured_piece = captured;
        remove_piece(from);

        if (captured != Piece::None) {
            remove_piece(to);
            if (const auto hp = piece_type_to_hand(piece_type(captured)); hp.has_value()) {
                const auto hi = hand_piece_index(*hp);
                const uint8_t old_cnt = hand_[ci][hi];
                const uint8_t new_cnt = static_cast<uint8_t>(old_cnt + 1);
                hand_[ci][hi] = new_cnt;
                hash_ ^= z.hand[ci][hi][old_cnt];
                hash_ ^= z.hand[ci][hi][new_cnt];
            }
        }

        const PieceType moved_pt = piece_type(moved);
        const PieceType placed_pt = m.is_promote() ? promote_piece_type(moved_pt) : moved_pt;
        put_piece(to, make_piece(us, placed_pt));
    }

    side_to_move_ = them;
    hash_ ^= z.side_white;
    ++ply_;

    history_.push_back({hash_, in_check(side_to_move_)});
}

void Position::undo_move(Move m, const UndoState& undo) {
    if (!history_.empty()) {
        history_.pop_back();
    }

    side_to_move_ = ~side_to_move_;
    const Color us = side_to_move_;
    const auto ci = color_index(us);

    if (m.is_drop()) {
        const HandPiece hp = m.drop_piece();
        const auto hi = hand_piece_index(hp);
        remove_piece(m.to());
        ++hand_[ci][hi];
    } else {
        const Square from = m.from();
        const Square to = m.to();
        const Piece placed = board_[static_cast<std::size_t>(to)];
        remove_piece(to);

        const PieceType placed_pt = piece_type(placed);
        const PieceType orig_pt = m.is_promote() ? unpromote_piece_type(placed_pt) : placed_pt;
        put_piece(from, make_piece(us, orig_pt));

        if (undo.captured_piece != Piece::None) {
            put_piece(to, undo.captured_piece);
            if (const auto hp = piece_type_to_hand(piece_type(undo.captured_piece)); hp.has_value()) {
                --hand_[ci][hand_piece_index(*hp)];
            }
        }
    }

    hash_ = undo.prev_hash;
    ply_ = undo.prev_ply;
}

std::optional<Move> Position::parse_usi_move(std::string_view usi) const {
    const auto m = Move::from_usi(usi);
    if (!m.has_value()) {
        return std::nullopt;
    }
    if (!is_legal_move(*this, *m)) {
        return std::nullopt;
    }
    return m;
}

int Position::repetition_count() const noexcept {
    int count = 0;
    for (const auto& entry : history_) {
        if (entry.hash == hash_) {
            ++count;
        }
    }
    return count;
}

RepetitionStatus Position::repetition_status() const noexcept {
    if (history_.size() < 5) {
        return RepetitionStatus::None;
    }

    const std::size_t cur = history_.size() - 1;
    int count = 0;
    std::size_t first_idx = cur;
    for (std::size_t i = 0; i <= cur; ++i) {
        if (history_[i].hash == hash_) {
            if (count == 0) {
                first_idx = i;
            }
            ++count;
        }
    }

    if (count < 4) {
        return RepetitionStatus::None;
    }

    // Between first_idx and cur (which have the same side_to_move_):
    // - Indices first_idx + 1, first_idx + 3, ..., cur - 1 are positions right after
    //   current side moved (opponent to move). If all are in_check, current side
    //   perpetually checked -> Loss for current side.
    // - Indices first_idx + 2, first_idx + 4, ..., cur are positions right after
    //   opponent moved (current side to move). If all are in_check, opponent
    //   perpetually checked -> Win for current side.
    bool us_perpetual_check = true;
    bool them_perpetual_check = true;

    for (std::size_t i = first_idx + 1; i <= cur; ++i) {
        if (((i - first_idx) & 1u) == 1u) {
            if (!history_[i].in_check) {
                us_perpetual_check = false;
            }
        } else {
            if (!history_[i].in_check) {
                them_perpetual_check = false;
            }
        }
    }

    if (us_perpetual_check) {
        return RepetitionStatus::Loss;
    }
    if (them_perpetual_check) {
        return RepetitionStatus::Win;
    }
    return RepetitionStatus::Draw;
}

} // namespace shogi
