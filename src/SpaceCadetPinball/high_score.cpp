#include "pch.h"
#include "high_score.h"

#include "options.h"
#include "pb.h"
#include "score.h"
#include "translations.h"

bool high_score::dlg_enter_name = false;
bool high_score::ShowDialog = false;
int high_score::EntryLimit = high_score::DefaultLimit;
high_score_entry high_score::DlgData{};
std::vector<high_score_entry> high_score::ScoreQueue{};
std::vector<high_score_struct> high_score::Entries{};
high_score_struct high_score::highscore_table[5]{};

namespace
{
	std::string TrimName(const char* raw)
	{
		if (!raw) return {};
		std::string s(raw);
		const char* ws = " \t\r\n";
		size_t first = s.find_first_not_of(ws);
		if (first == std::string::npos) return {};
		size_t last = s.find_last_not_of(ws);
		return s.substr(first, last - first + 1);
	}

	bool NamesEqualInsensitive(const char* a, const char* b)
	{
		std::string sa = TrimName(a);
		std::string sb = TrimName(b);
		if (sa.size() != sb.size() || sa.empty()) return false;
		for (size_t i = 0; i < sa.size(); ++i)
		{
			if (std::tolower(static_cast<unsigned char>(sa[i])) !=
				std::tolower(static_cast<unsigned char>(sb[i])))
				return false;
		}
		return true;
	}
}

void high_score::sync_top5_and_sort()
{
	// Remove invalid rows and deduplicate case-insensitively keeping highest score per player
	std::vector<high_score_struct> clean;
	clean.reserve(Entries.size());
	for (auto e : Entries)
	{
		e.Name[sizeof(e.Name) - 1] = 0;
		std::string trimmed = TrimName(e.Name);
		if (trimmed.empty() || e.Score <= 0)
			continue;
		snprintf(e.Name, sizeof(e.Name), "%s", trimmed.c_str());

		bool merged = false;
		for (auto& existing : clean)
		{
			if (NamesEqualInsensitive(existing.Name, e.Name))
			{
				if (e.Score > existing.Score)
					existing = e;
				merged = true;
				break;
			}
		}
		if (!merged)
			clean.push_back(e);
	}

	std::stable_sort(clean.begin(), clean.end(), [](const high_score_struct& a, const high_score_struct& b) {
		return a.Score > b.Score;
	});

	const int limit = Clamp(EntryLimit, MinLimit, MaxLimit);
	if (static_cast<int>(clean.size()) > limit)
		clean.resize(static_cast<size_t>(limit));
	Entries = std::move(clean);

	for (int i = 0; i < 5; ++i)
	{
		if (i < static_cast<int>(Entries.size()))
		{
			highscore_table[i] = Entries[i];
		}
		else
		{
			highscore_table[i].Score = -999;
			highscore_table[i].Name[0] = 0;
		}
	}
}

int high_score::find_name_index(const char* name)
{
	for (size_t i = 0; i < Entries.size(); ++i)
	{
		if (NamesEqualInsensitive(Entries[i].Name, name))
			return static_cast<int>(i);
	}
	return -1;
}

int high_score::get_entry_limit()
{
	return Clamp(EntryLimit, MinLimit, MaxLimit);
}

void high_score::set_entry_limit(int limit)
{
	EntryLimit = Clamp(limit, MinLimit, MaxLimit);
	sync_top5_and_sort();
}

int high_score::read()
{
	char Buffer[32];

	clear_table();
	EntryLimit = Clamp(options::get_int("HighScoreLimit", DefaultLimit), MinLimit, MaxLimit);
	const int savedCount = options::get_int("HighScoreCount", -1);

	if (savedCount < 0)
	{
		// Legacy 5-slot format compatibility
		int checkSum = 0;
		high_score_struct legacy[5]{};
		for (int position = 0; position < 5; ++position)
		{
			legacy[position].Score = -999;
			snprintf(Buffer, sizeof Buffer, "%d.Name", position);
			auto name = options::GetSetting(Buffer, "");
			snprintf(legacy[position].Name, sizeof(legacy[position].Name), "%s", name.c_str());

			snprintf(Buffer, sizeof Buffer, "%d.Score", position);
			legacy[position].Score = options::get_int(Buffer, -999);

			for (int i = static_cast<int>(strlen(legacy[position].Name)); --i >= 0; checkSum += legacy[position].Name[i])
			{
			}
			checkSum += legacy[position].Score;
		}
		auto verification = options::get_int("Verification", 7);
		if (checkSum == verification)
		{
			for (int position = 0; position < 5; ++position)
				Entries.push_back(legacy[position]);
		}
		sync_top5_and_sort();
		return 0;
	}

	const int count = Clamp(savedCount, 0, MaxLimit);
	int checkSum = 0;
	std::vector<high_score_struct> loaded;
	loaded.reserve(static_cast<size_t>(count));
	for (int position = 0; position < count; ++position)
	{
		high_score_struct item{};
		snprintf(Buffer, sizeof Buffer, "%d.Name", position);
		auto name = options::GetSetting(Buffer, "");
		snprintf(item.Name, sizeof(item.Name), "%s", name.c_str());

		snprintf(Buffer, sizeof Buffer, "%d.Score", position);
		item.Score = options::get_int(Buffer, -999);

		for (int i = static_cast<int>(strlen(item.Name)); --i >= 0; checkSum += item.Name[i])
		{
		}
		checkSum += item.Score;
		loaded.push_back(item);
	}

	auto verification = options::get_int("Verification", 7);
	if (checkSum == verification)
		Entries = std::move(loaded);
	sync_top5_and_sort();
	return 0;
}

int high_score::write()
{
	char Buffer[32];

	sync_top5_and_sort();
	options::set_int("HighScoreLimit", get_entry_limit());
	const int count = static_cast<int>(Entries.size());
	options::set_int("HighScoreCount", count);

	int checkSum = 0;
	for (int position = 0; position < count; ++position)
	{
		const auto& tablePtr = Entries[static_cast<size_t>(position)];

		snprintf(Buffer, sizeof Buffer, "%d.Name", position);
		options::SetSetting(Buffer, tablePtr.Name);

		snprintf(Buffer, sizeof Buffer, "%d.Score", position);
		options::set_int(Buffer, tablePtr.Score);

		for (int i = static_cast<int>(strlen(tablePtr.Name)); --i >= 0; checkSum += tablePtr.Name[i])
		{
		}
		checkSum += tablePtr.Score;
	}

	options::set_int("Verification", checkSum);
	return 0;
}

void high_score::clear_table()
{
	Entries.clear();
	for (auto& table : highscore_table)
	{
		table.Score = -999;
		table.Name[0] = 0;
	}
}

int high_score::get_score_position(int score)
{
	if (score <= 0)
		return -1;

	const int limit = get_entry_limit();
	const int curCount = static_cast<int>(Entries.size());
	for (int position = 0; position < curCount; ++position)
	{
		if (Entries[static_cast<size_t>(position)].Score < score)
			return position;
	}
	if (curCount < limit)
		return curCount;
	return -1;
}

void high_score::place_new_score_into(high_score_entry data)
{
	if (data.Entry.Score <= 0)
		return;

	std::string trimmed = TrimName(data.Entry.Name);
	if (trimmed.empty())
		trimmed = "Player";

	high_score_struct newEntry{};
	snprintf(newEntry.Name, sizeof(newEntry.Name), "%s", trimmed.c_str());
	newEntry.Score = data.Entry.Score;

	// If player name already exists, relocate/update that record instead of duplicating rows
	const int existingIdx = find_name_index(newEntry.Name);
	if (existingIdx >= 0)
	{
		newEntry.Score = std::max(Entries[static_cast<size_t>(existingIdx)].Score, newEntry.Score);
		Entries.erase(Entries.begin() + existingIdx);
	}

	// Recompute insertion index against current sorted list (handles arbitrary counts & duplicate removals)
	int insertPos = static_cast<int>(Entries.size());
	for (int i = 0; i < static_cast<int>(Entries.size()); ++i)
	{
		if (Entries[static_cast<size_t>(i)].Score < newEntry.Score)
		{
			insertPos = i;
			break;
		}
	}

	const int limit = get_entry_limit();
	if (insertPos < limit)
	{
		Entries.insert(Entries.begin() + insertPos, newEntry);
	}
	sync_top5_and_sort();
}

void high_score::show_high_score_dialog()
{
	ShowDialog = true;
}

void high_score::show_and_set_high_score_dialog(high_score_entry score)
{
	ScoreQueue.insert(ScoreQueue.begin(), score);
	ShowDialog = true;
}

void high_score::RenderHighScoreDialog()
{
	if (ShowDialog == true)
	{
		ShowDialog = false;
		if (!ImGui::IsPopupOpen(pb::get_rc_string(Msg::HIGHSCORES_Caption)))
		{
			dlg_enter_name = false;
			while (!ScoreQueue.empty())
			{
				DlgData = ScoreQueue.back();
				ScoreQueue.pop_back();
				DlgData.Position = get_score_position(DlgData.Entry.Score);
				if (DlgData.Position != -1)
				{
					dlg_enter_name = true;
					break;
				}
			}

			ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
			ImGui::OpenPopup(pb::get_rc_string(Msg::HIGHSCORES_Caption));
		}
	}

	bool unused_open = true, textBoxSubmit = false;
	if (ImGui::BeginPopupModal(pb::get_rc_string(Msg::HIGHSCORES_Caption), &unused_open, ImGuiWindowFlags_AlwaysAutoResize))
	{
		// Allow user to inspect/increase high-score table capacity cleanly without losing records
		int curLimit = get_entry_limit();
		ImGui::AlignTextToFramePadding();
		ImGui::Text("Records Limit (%zu/%d):", Entries.size(), curLimit);
		ImGui::SameLine();
		for (int opt : {5, 10, 20, 50})
		{
			char lbl[12];
			snprintf(lbl, sizeof lbl, "%d", opt);
			bool active = (curLimit == opt);
			if (active)
				ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.48f, 0.85f, 1.0f));
			if (ImGui::SmallButton(lbl))
			{
				set_entry_limit(opt);
				if (dlg_enter_name)
				{
					DlgData.Position = get_score_position(DlgData.Entry.Score);
					if (DlgData.Position < 0)
						dlg_enter_name = false;
				}
				write();
			}
			if (active)
				ImGui::PopStyleColor();
			ImGui::SameLine();
		}
		ImGui::NewLine();

		const int limit = get_entry_limit();
		int totalRows = static_cast<int>(Entries.size()) + (dlg_enter_name ? 1 : 0);
		totalRows = Clamp(totalRows, 5, limit);

		const float tableH = totalRows > 10 ? 310.0f : 0.0f;
		const ImGuiTableFlags tFlags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
			(totalRows > 10 ? ImGuiTableFlags_ScrollY : 0);

		if (ImGui::BeginTable("table1", 3, tFlags, ImVec2(430.0f, tableH)))
		{
			char buf[36];
			ImGui::TableSetupColumn(pb::get_rc_string(Msg::HIGHSCORES_Rank), ImGuiTableColumnFlags_WidthFixed, 45.0f);
			ImGui::TableSetupColumn(pb::get_rc_string(Msg::HIGHSCORES_Name), ImGuiTableColumnFlags_WidthStretch);
			ImGui::TableSetupColumn(pb::get_rc_string(Msg::HIGHSCORES_Score), ImGuiTableColumnFlags_WidthFixed, 120.0f);
			ImGui::TableSetupScrollFreeze(0, 1);
			ImGui::TableHeadersRow();

			for (int offset = 0, row = 0; row < totalRows; row++)
			{
				ImGui::TableNextRow();
				ImGui::TableNextColumn();
				snprintf(buf, sizeof buf, "%d", row + 1);
				ImGui::TextUnformatted(buf);

				int entryIdx = row + offset;
				int rowScore = -999;
				const char* rowName = "";
				if (dlg_enter_name && DlgData.Position == row)
				{
					offset = -1;
					rowScore = DlgData.Entry.Score;
				}
				else if (entryIdx >= 0 && entryIdx < static_cast<int>(Entries.size()))
				{
					rowScore = Entries[static_cast<size_t>(entryIdx)].Score;
					rowName = Entries[static_cast<size_t>(entryIdx)].Name;
				}

				ImGui::TableNextColumn();
				if (dlg_enter_name && DlgData.Position == row)
				{
					ImGui::PushItemWidth(-1.0f);
					if (ImGui::IsWindowAppearing())
					{
						ImGui::SetKeyboardFocusHere(0);
					}
					if (ImGui::InputText("##HSName", DlgData.Entry.Name, IM_ARRAYSIZE(DlgData.Entry.Name),
						ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll))
					{
						textBoxSubmit = true;
					}
					ImGui::PopItemWidth();
				}
				else
				{
					ImGui::TextUnformatted(rowName);
				}

				ImGui::TableNextColumn();
				score::string_format(rowScore, buf);
				ImGui::TextUnformatted(buf);
			}
			ImGui::EndTable();
		}

		// Live duplicate-name feedback when entering a new high score
		if (dlg_enter_name)
		{
			const int dupIdx = find_name_index(DlgData.Entry.Name);
			if (dupIdx >= 0)
			{
				const auto& dup = Entries[static_cast<size_t>(dupIdx)];
				char sBuf[32];
				score::string_format(dup.Score, sBuf);
				if (DlgData.Entry.Score >= dup.Score)
				{
					ImGui::TextColored(ImVec4(0.45f, 0.90f, 1.0f, 1.0f),
						"Existing '%s' (#%d: %s) will move up to #%d.",
						dup.Name, dupIdx + 1, sBuf, DlgData.Position + 1);
				}
				else
				{
					ImGui::TextColored(ImVec4(1.0f, 0.80f, 0.35f, 1.0f),
						"Existing '%s' (#%d: %s) is higher and will stay.",
						dup.Name, dupIdx + 1, sBuf);
				}
			}
		}

		if (ImGui::Button(pb::get_rc_string(Msg::GenericOk)) || textBoxSubmit)
		{
			if (dlg_enter_name)
			{
				place_new_score_into(DlgData);
				dlg_enter_name = false;
				write();
			}
			ImGui::CloseCurrentPopup();
		}

		ImGui::SameLine();
		if (ImGui::Button(pb::get_rc_string(Msg::GenericCancel)))
		{
			dlg_enter_name = false;
			ImGui::CloseCurrentPopup();
		}

		ImGui::SameLine();
		if (ImGui::Button(pb::get_rc_string(Msg::HIGHSCORES_Clear)))
		{
			ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
			ImGui::OpenPopup("Confirm");
		}
		if (ImGui::BeginPopupModal("Confirm", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
		{
			ImGui::TextUnformatted(pb::get_rc_string(Msg::STRING141));
			if (ImGui::Button(pb::get_rc_string(Msg::GenericOk), ImVec2(120, 0)))
			{
				clear_table();
				write();
				if (dlg_enter_name)
				{
					// Re-anchor active pending entry cleanly to Rank #1 after clearing previous records
					DlgData.Position = get_score_position(DlgData.Entry.Score);
				}
				ImGui::CloseCurrentPopup();
			}
			ImGui::SetItemDefaultFocus();
			ImGui::SameLine();
			if (ImGui::Button(pb::get_rc_string(Msg::GenericCancel), ImVec2(120, 0)))
			{
				ImGui::CloseCurrentPopup();
			}
			ImGui::EndPopup();
		}

		ImGui::EndPopup();

		// Reenter dialog for the next score in the queue
		if (!ImGui::IsPopupOpen(pb::get_rc_string(Msg::HIGHSCORES_Caption)) && !ScoreQueue.empty())
		{
			ShowDialog = true;
		}
	}
}
