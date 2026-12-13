#pragma once

struct high_score_struct
{
	char Name[32];
	int Score;
};

struct high_score_entry
{	
	high_score_struct Entry;
	int Position;
};


class high_score
{
public:
	static constexpr int MinLimit = 5;
	static constexpr int MaxLimit = 50;
	static constexpr int DefaultLimit = 10;

	static high_score_struct highscore_table[5];

	static int read();
	static int write();
	static int get_score_position(int score);
	static int get_entry_limit();
	static void set_entry_limit(int limit);

	static void show_high_score_dialog();
	static void show_and_set_high_score_dialog(high_score_entry score);
	static void RenderHighScoreDialog();

#ifdef _DEBUG
	// Unit-testable non-UI helper hooks if ever needed
#endif
	static void ClearAllForTest() { clear_table(); }
	static void PlaceScoreForTest(high_score_entry data) { place_new_score_into(data); }
	static const std::vector<high_score_struct>& GetEntries() { return Entries; }

private:
	static bool dlg_enter_name;
	static high_score_entry DlgData;
	static bool ShowDialog;
	static int EntryLimit;
	static std::vector<high_score_entry> ScoreQueue;
	static std::vector<high_score_struct> Entries;

	static void clear_table();
	static void sync_top5_and_sort();
	static int find_name_index(const char* name);
	static void place_new_score_into(high_score_entry data);
};
