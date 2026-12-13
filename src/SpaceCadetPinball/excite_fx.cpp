#include "pch.h"
#include "excite_fx.h"

#include "GroupData.h"
#include "high_score.h"
#include "loader.h"
#include "options.h"
#include "pb.h"
#include "proj.h"
#include "render.h"
#include "score.h"
#include "TBall.h"
#include "TLight.h"
#include "TLightGroup.h"
#include "TPinballComponent.h"
#include "TPinballTable.h"
#include "TSink.h"

#include <cmath>

namespace
{
	constexpr int kMaxSparks = 256;
	constexpr int kMaxRings = 32;
	constexpr int kMaxArcs = 36;
	constexpr int kMaxBeams = 16;
	constexpr int kMaxGlows = 48;

	struct BallTrailBuffer
	{
		ExciteTrailSample Samples[excite_fx::TrailCapacity]{};
		int Count = 0;
		bool WasActive = false;
		float LastX12 = 0.0f;
		float LastY12 = 0.0f;
	};

	BallTrailBuffer g_trails[excite_fx::MaxBalls]{};
	ExciteSpark g_sparks[kMaxSparks]{};
	int g_sparkCount = 0;
	ExciteRing g_rings[kMaxRings]{};
	int g_ringCount = 0;
	ExciteArc g_arcs[kMaxArcs]{};
	int g_arcCount = 0;
	ExciteBeam g_beams[kMaxBeams]{};
	int g_beamCount = 0;
	ExciteGlow g_glows[kMaxGlows]{};
	int g_glowCount = 0;

	// Isolated visual-only PRNG (never touches gameplay maths::RandFloat)
	uint32_t g_rngState = 0x5EEDBEEFu;
	float FxRand01()
	{
		g_rngState ^= g_rngState << 13;
		g_rngState ^= g_rngState >> 17;
		g_rngState ^= g_rngState << 5;
		return static_cast<float>(g_rngState & 0x00FFFFFFu) / 16777216.0f;
	}
	float FxRandRange(float lo, float hi)
	{
		return lo + (hi - lo) * FxRand01();
	}

	float g_fxTime = 0.0f;
	float g_ballEnergy = 0.0f;
	float g_eventPulse = 0.0f;
	float g_eventR = 0.30f, g_eventG = 0.85f, g_eventB = 1.00f;
	float g_shakeMag = 0.0f;
	float g_shakeX12 = 0.0f;
	float g_shakeY12 = 0.0f;
	float g_idleArcCooldown = 0.0f;
	float g_laserSweepTimer = 0.0f;
	bool g_highScoreBeatenThisGame = false;
	TPinballTable* g_cachedTable = nullptr;

	// Cached landmark positions in 12x coordinates
	bool g_landmarksValid = false;
	float g_centerX12 = 2190.0f;
	float g_centerY12 = 3230.0f;
	float g_centerR12 = 540.0f;
	float g_plungerX12 = 3954.0f;
	float g_plungerY12 = 4560.0f;
	TLightGroup* g_middleCircle = nullptr;
	std::vector<std::pair<float, float>> g_attackBumpers12;

	bool GetComponentCenter12(const TPinballComponent* comp, float& outX12, float& outY12)
	{
		if (!comp)
			return false;
		if (comp->RenderSprite && comp->RenderSprite->BmpRect.Width > 0 && comp->RenderSprite->BmpRect.Height > 0)
		{
			const auto& r = comp->RenderSprite->BmpRect;
			outX12 = (static_cast<float>(r.XPosition) + static_cast<float>(r.Width) * 0.5f) * 12.0f;
			outY12 = (static_cast<float>(r.YPosition) + static_cast<float>(r.Height) * 0.5f) * 12.0f;
			return true;
		}
		if (comp->ListBitmap && !comp->ListBitmap->empty() && comp->ListBitmap->at(0).Bmp)
		{
			const auto* bmp = comp->ListBitmap->at(0).Bmp;
			const int xOff = pb::MainTable ? pb::MainTable->XOffset : 137;
			const int yOff = pb::MainTable ? pb::MainTable->YOffset : 2;
			outX12 = (static_cast<float>(bmp->XPosition - xOff) + static_cast<float>(bmp->Width) * 0.5f) * 12.0f;
			outY12 = (static_cast<float>(bmp->YPosition - yOff) + static_cast<float>(bmp->Height) * 0.5f) * 12.0f;
			return true;
		}
		return false;
	}

	void EnsureLandmarks()
	{
		if (!pb::MainTable)
			return;
		if (g_cachedTable != pb::MainTable)
		{
			g_landmarksValid = false;
			g_cachedTable = pb::MainTable;
		}
		if (g_landmarksValid)
			return;

		g_attackBumpers12.clear();
		for (int i = 1; i <= 3; ++i)
		{
			char name[16];
			snprintf(name, sizeof name, "a_bump%d", i);
			float bx = 0.0f, by = 0.0f;
			if (GetComponentCenter12(pb::MainTable->find_component(name), bx, by))
				g_attackBumpers12.push_back({bx, by});
		}

		g_middleCircle = dynamic_cast<TLightGroup*>(pb::MainTable->find_component("middle_circle"));
		if (auto* outerCircle = dynamic_cast<TLightGroup*>(pb::MainTable->find_component("outer_circle")))
		{
			if (!outerCircle->List.empty())
			{
				double sx = 0.0, sy = 0.0;
				int n = 0;
				for (const auto* lt : outerCircle->List)
				{
					float lx = 0.0f, ly = 0.0f;
					if (GetComponentCenter12(lt, lx, ly))
					{
						sx += lx;
						sy += ly;
						n++;
					}
				}
				if (n > 0)
				{
					g_centerX12 = static_cast<float>(sx / n);
					g_centerY12 = static_cast<float>(sy / n);
					double sr = 0.0;
					for (const auto* lt : outerCircle->List)
					{
						float lx = 0.0f, ly = 0.0f;
						if (GetComponentCenter12(lt, lx, ly))
							sr += std::hypot(lx - g_centerX12, ly - g_centerY12);
					}
					g_centerR12 = static_cast<float>(sr / n);
				}
			}
		}

		if (auto* plungerComp = reinterpret_cast<const TPinballComponent*>(pb::MainTable->Plunger))
		{
			if (plungerComp->RenderSprite && plungerComp->RenderSprite->BmpRect.Width > 0)
			{
				const auto& r = plungerComp->RenderSprite->BmpRect;
				g_plungerX12 = (static_cast<float>(r.XPosition) + static_cast<float>(r.Width) * 0.5f) * 12.0f;
				g_plungerY12 = static_cast<float>(r.YPosition) * 12.0f;
			}
		}

		g_landmarksValid = true;
	}

	void AddSpark(float x12, float y12, float vx12, float vy12, float maxLife, float size12, float r, float g, float b)
	{
		int slot = g_sparkCount < kMaxSparks ? g_sparkCount++ : static_cast<int>(FxRand01() * kMaxSparks) % kMaxSparks;
		g_sparks[slot] = {x12, y12, vx12, vy12, 0.0f, maxLife, size12, r, g, b};
	}

	void AddRing(float x12, float y12, float startR12, float endR12, float thick12, float maxLife, float r, float g, float b, float intensity)
	{
		int slot = g_ringCount < kMaxRings ? g_ringCount++ : static_cast<int>(FxRand01() * kMaxRings) % kMaxRings;
		g_rings[slot] = {x12, y12, startR12, endR12, thick12, 0.0f, maxLife, r, g, b, intensity};
	}

	void AddArc(float x1, float y1, float x2, float y2, float maxLife, float width12, float r, float g, float b, float intensity)
	{
		int slot = g_arcCount < kMaxArcs ? g_arcCount++ : static_cast<int>(FxRand01() * kMaxArcs) % kMaxArcs;
		g_arcs[slot] = {x1, y1, x2, y2, 0.0f, maxLife, width12, FxRandRange(0.0f, 100.0f), r, g, b, intensity};
	}

	void AddBeam(float x1, float y1, float x2, float y2, float maxLife, float width12, float r, float g, float b, float intensity)
	{
		int slot = g_beamCount < kMaxBeams ? g_beamCount++ : static_cast<int>(FxRand01() * kMaxBeams) % kMaxBeams;
		g_beams[slot] = {x1, y1, x2, y2, 0.0f, maxLife, width12, r, g, b, intensity};
	}

	void AddGlow(float x12, float y12, float rx12, float ry12, float maxLife, float r, float g, float b, float intensity)
	{
		int slot = g_glowCount < kMaxGlows ? g_glowCount++ : static_cast<int>(FxRand01() * kMaxGlows) % kMaxGlows;
		g_glows[slot] = {x12, y12, rx12, ry12, 0.0f, maxLife, r, g, b, intensity};
	}

	void AddShake(float pixels1x)
	{
		const int lvl = options::Options.ExciteLevel.V;
		if (lvl < 2 || pb::quickFlag)
			return;
		const float scale = (lvl == 2) ? 0.35f : (lvl == 3 ? 0.72f : 1.0f);
		const float clamped = std::min(5.0f, pixels1x * scale);
		g_shakeMag = std::min(5.5f, std::max(g_shakeMag, clamped));
	}

	void SetEventPulse(float strength, float r, float g, float b)
	{
		g_eventPulse = std::min(1.6f, std::max(g_eventPulse, strength));
		g_eventR = r;
		g_eventG = g;
		g_eventB = b;
	}

	template <typename T>
	void UpdatePool(T* arr, int& count, float dt)
	{
		int writeIdx = 0;
		for (int i = 0; i < count; ++i)
		{
			arr[i].Age += dt;
			if (arr[i].Age < arr[i].MaxLife)
			{
				if (writeIdx != i)
					arr[writeIdx] = arr[i];
				writeIdx++;
			}
		}
		count = writeIdx;
	}
}

void excite_fx::Reset()
{
	for (auto& t : g_trails)
	{
		t.Count = 0;
		t.WasActive = false;
	}
	g_sparkCount = 0;
	g_ringCount = 0;
	g_arcCount = 0;
	g_beamCount = 0;
	g_glowCount = 0;
	g_ballEnergy = 0.0f;
	g_eventPulse = 0.0f;
	g_shakeMag = 0.0f;
	g_shakeX12 = 0.0f;
	g_shakeY12 = 0.0f;
	g_laserSweepTimer = 0.0f;
	g_highScoreBeatenThisGame = false;
	g_middleCircle = nullptr;
	g_landmarksValid = false;
}

void excite_fx::Update(double dtSec)
{
	const float dt = static_cast<float>(std::clamp(dtSec, 0.0, 0.05));
	g_fxTime += dt;

	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0)
	{
		g_sparkCount = 0;
		g_ringCount = 0;
		g_arcCount = 0;
		g_beamCount = 0;
		g_glowCount = 0;
		g_ballEnergy = 0.0f;
		g_eventPulse = 0.0f;
		g_shakeMag = 0.0f;
		g_shakeX12 = 0.0f;
		g_shakeY12 = 0.0f;
		for (auto& t : g_trails) t.Count = 0;
		return;
	}

	EnsureLandmarks();

	// Advance particle & effect lifetimes
	for (int i = 0; i < g_sparkCount; ++i)
	{
		g_sparks[i].X12 += g_sparks[i].Vx12 * dt;
		g_sparks[i].Y12 += g_sparks[i].Vy12 * dt;
		g_sparks[i].Vx12 *= std::exp(-3.4f * dt);
		g_sparks[i].Vy12 = g_sparks[i].Vy12 * std::exp(-3.4f * dt) + 620.0f * dt;
	}
	UpdatePool(g_sparks, g_sparkCount, dt);
	UpdatePool(g_rings, g_ringCount, dt);
	UpdatePool(g_arcs, g_arcCount, dt);
	UpdatePool(g_beams, g_beamCount, dt);
	UpdatePool(g_glows, g_glowCount, dt);

	g_eventPulse *= std::exp(-2.1f * dt);
	if (g_eventPulse < 0.002f) g_eventPulse = 0.0f;

	// Damped micro camera tremor (visual offset only; physics unaffected)
	if (g_shakeMag > 0.02f)
	{
		const float ang = g_fxTime * 95.0f + FxRandRange(-0.5f, 0.5f);
		g_shakeX12 = std::cos(ang) * g_shakeMag * 12.0f;
		g_shakeY12 = std::sin(ang * 1.13f) * g_shakeMag * 12.0f;
		g_shakeMag *= std::exp(-15.0f * dt);
	}
	else
	{
		g_shakeMag = 0.0f;
		g_shakeX12 = 0.0f;
		g_shakeY12 = 0.0f;
	}

	// Track live balls for smooth sub-pixel comet trails
	float maxBallSpeed = 0.0f;
	if (pb::MainTable)
	{
		if (pb::MainTable->CurScore == 0 && pb::MainTable->BallCount == pb::MainTable->MaxBallCount)
			g_highScoreBeatenThisGame = false;

		// Detect beating #1 High Score live during gameplay
		const int topScore = high_score::highscore_table[0].Score;
		if (!g_highScoreBeatenThisGame && topScore > 0 && pb::MainTable->CurScore > topScore && !pb::MainTable->CheatsUsed)
		{
			g_highScoreBeatenThisGame = true;
			OnEpicEvent(ExciteEpicType::NewHighScore);
		}

		const auto& balls = pb::MainTable->BallList;
		const int numBalls = std::min(MaxBalls, static_cast<int>(balls.size()));
		for (int bi = 0; bi < numBalls; ++bi)
		{
			const TBall* ball = balls[bi];
			BallTrailBuffer& tb = g_trails[bi];
			if (!ball || !ball->ActiveFlag || pb::MainTable->TiltLockFlag)
			{
				tb.WasActive = false;
				tb.Count = 0;
				continue;
			}

			const vector2 p2f = proj::xform_to_2df(ball->Position);
			const float cx12 = p2f.X * 12.0f;
			const float cy12 = p2f.Y * 12.0f;
			const float spd = ball->Speed;
			maxBallSpeed = std::max(maxBallSpeed, spd);

			float zNorm = 0.5f;
			if (ball->RenderSprite)
				zNorm = std::clamp(static_cast<float>(ball->RenderSprite->Depth) / 65535.0f, 0.001f, 0.995f);

			const float jumpDist = tb.WasActive ? std::hypot(cx12 - tb.LastX12, cy12 - tb.LastY12) : 0.0f;
			const bool teleported = !tb.WasActive || jumpDist > 420.0f;

			// Age out old trail samples so the tail always tracks recent velocity tightly
			const float maxTrailAge = (lvl == 1) ? 0.14f : (lvl == 2 ? 0.18f : (lvl == 3 ? 0.21f : 0.24f));
			int keepStart = 0;
			for (int k = 0; k < tb.Count; ++k)
			{
				tb.Samples[k].Age += dt;
				if (tb.Samples[k].Age > maxTrailAge)
					keepStart = k + 1;
			}
			if (keepStart > 0)
			{
				int rem = std::max(0, tb.Count - keepStart);
				for (int k = 0; k < rem; ++k)
					tb.Samples[k] = tb.Samples[k + keepStart];
				tb.Count = rem;
			}

			// Break trail cleanly on teleports OR sharp collision bounces (dot < 0.30) to prevent miter kinks
			bool sharpBounce = false;
			if (!teleported && tb.Count >= 2 && jumpDist > 4.0f)
			{
				const auto& prevP = tb.Samples[tb.Count - 2];
				const auto& lastP = tb.Samples[tb.Count - 1];
				float v1x = lastP.X12 - prevP.X12;
				float v1y = lastP.Y12 - prevP.Y12;
				float l1 = std::hypot(v1x, v1y);
				float v2x = cx12 - lastP.X12;
				float v2y = cy12 - lastP.Y12;
				float l2 = std::hypot(v2x, v2y);
				if (l1 > 2.0f && l2 > 2.0f)
				{
					float dot = (v1x * v2x + v1y * v2y) / (l1 * l2);
					if (dot < 0.30f)
						sharpBounce = true;
				}
			}

			if (teleported)
			{
				tb.Count = 0;
			}
			else if (sharpBounce && tb.Count >= 1)
			{
				tb.Samples[0] = tb.Samples[tb.Count - 1];
				tb.Samples[0].Age = 0.0f;
				tb.Count = 1;
			}

			const int maxTrail = (lvl == 1) ? 14 : (lvl == 2 ? 18 : (lvl == 3 ? 22 : TrailCapacity));
			bool pushSample = (tb.Count == 0) || (jumpDist >= 8.0f);
			if (pushSample)
			{
				if (tb.Count >= maxTrail)
				{
					for (int k = 0; k < maxTrail - 1; ++k)
						tb.Samples[k] = tb.Samples[k + 1];
					tb.Count = maxTrail - 1;
				}
				tb.Samples[tb.Count++] = {cx12, cy12, zNorm, spd, 0.0f, teleported};
				tb.LastX12 = cx12;
				tb.LastY12 = cy12;
			}
			else if (tb.Count > 0)
			{
				// Always keep head locked tightly to exact current ball center
				tb.Samples[tb.Count - 1] = {cx12, cy12, zNorm, spd, 0.0f, false};
			}

			// Enforce crisp spatial arc-length limit (400..760 12x units ~ 3-4 ball diameters, PICS/4.webp)
			const float maxArcLen12 = (lvl == 1) ? 400.0f : (lvl == 2 ? 520.0f : (lvl == 3 ? 640.0f : 760.0f));
			if (tb.Count >= 2)
			{
				float accum = 0.0f;
				int cutIdx = 0;
				for (int k = tb.Count - 1; k >= 1; --k)
				{
					accum += std::hypot(tb.Samples[k].X12 - tb.Samples[k - 1].X12, tb.Samples[k].Y12 - tb.Samples[k - 1].Y12);
					if (accum > maxArcLen12)
					{
						cutIdx = k;
						break;
					}
				}
				if (cutIdx > 0)
				{
					int rem = tb.Count - cutIdx;
					for (int k = 0; k < rem; ++k)
						tb.Samples[k] = tb.Samples[k + cutIdx];
					tb.Count = rem;
				}
			}

			// Emit subtle speed ion motes behind fast balls in Levels 2-4
			if (lvl >= 2 && spd > 14.0f && !teleported)
			{
				const float chance = std::clamp((spd - 14.0f) * 0.025f * static_cast<float>(lvl - 1), 0.0f, 0.75f);
				if (FxRand01() < chance)
				{
					const float ang = FxRandRange(0.0f, 6.28318f);
					const float rShift = FxRandRange(10.0f, 45.0f);
					AddSpark(
						cx12 + std::cos(ang) * rShift,
						cy12 + std::sin(ang) * rShift,
						-ball->Direction.X * spd * 14.0f + FxRandRange(-220.0f, 220.0f),
						-ball->Direction.Y * spd * 14.0f + FxRandRange(-220.0f, 220.0f),
						FxRandRange(0.14f, 0.30f),
						FxRandRange(14.0f, 26.0f),
						lvl >= 4 ? 0.55f : 0.32f, 0.86f, 1.0f
					);
				}
			}

			tb.WasActive = true;
		}
		for (int bi = numBalls; bi < MaxBalls; ++bi)
		{
			g_trails[bi].WasActive = false;
			g_trails[bi].Count = 0;
		}
	}

	const float targetEnergy = std::clamp(maxBallSpeed / 26.0f, 0.0f, 1.4f);
	g_ballEnergy = g_ballEnergy + (targetEnergy - g_ballEnergy) * std::min(1.0f, dt * 6.0f);

	// Level 4: occasional subtle ambient lightning crackle between upper attack bumpers (PICS/3.jpg)
	if (lvl >= 4 && g_attackBumpers12.size() >= 3)
	{
		g_idleArcCooldown -= dt;
		if (g_idleArcCooldown <= 0.0f)
		{
			g_idleArcCooldown = FxRandRange(0.28f, 0.75f);
			int i0 = static_cast<int>(FxRand01() * 3.0f) % 3;
			int i1 = (i0 + 1 + static_cast<int>(FxRand01() * 2.0f)) % 3;
			AddArc(
				g_attackBumpers12[i0].first, g_attackBumpers12[i0].second,
				g_attackBumpers12[i1].first, g_attackBumpers12[i1].second,
				0.14f, 65.0f, 0.35f, 0.85f, 1.0f, 0.55f
			);
		}
	}

	// Sweeping twin celebration beams during Epic events (Levels 3-4)
	if (lvl >= 3 && g_laserSweepTimer > 0.0f)
	{
		const float prevT = g_laserSweepTimer;
		g_laserSweepTimer = std::max(0.0f, g_laserSweepTimer - dt);
		if (static_cast<int>(prevT * 18.0f) != static_cast<int>(g_laserSweepTimer * 18.0f))
		{
			const float p = 1.0f - (g_laserSweepTimer / 0.85f);
			const float sweepX = 720.0f + 2940.0f * (0.5f + 0.45f * std::sin(p * 6.28f));
			AddBeam(g_centerX12, g_centerY12, sweepX, 340.0f, 0.09f, 75.0f, g_eventR, g_eventG, g_eventB, 0.58f);
			AddBeam(g_centerX12, g_centerY12, 4380.0f - sweepX, 4520.0f, 0.09f, 75.0f, 0.45f, 0.88f, 1.0f, 0.50f);
		}
	}
}

void excite_fx::OnPlungerLaunch(float boostNorm, float x12, float y12)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0) return;

	EnsureLandmarks();
	const float px = (x12 > 0.0f) ? x12 : g_plungerX12;
	const float py = (y12 > 0.0f) ? y12 : g_plungerY12;
	const float power = std::clamp(boostNorm, 0.35f, 1.25f);

	// Thruster glow plume in launch lane (PICS/4.webp)
	AddGlow(px, py + 70.0f, 150.0f * power, 360.0f * power, 0.28f, 1.00f, 0.72f, 0.22f, 1.15f + 0.15f * lvl);
	AddGlow(px, py - 40.0f, 110.0f * power, 160.0f * power, 0.22f, 0.45f, 0.90f, 1.00f, 0.85f + 0.12f * lvl);

	const int count = (lvl == 1) ? 10 : (lvl == 2 ? 18 : 26);
	for (int i = 0; i < count; ++i)
	{
		const float vx = FxRandRange(-260.0f, 260.0f);
		const float vy = FxRandRange(-2200.0f, -600.0f) * power;
		const bool hot = (i % 3 != 0);
		AddSpark(
			px + FxRandRange(-36.0f, 36.0f),
			py + FxRandRange(-20.0f, 120.0f),
			vx, vy,
			FxRandRange(0.20f, 0.46f),
			FxRandRange(20.0f, 44.0f),
			hot ? 1.00f : 0.45f,
			hot ? FxRandRange(0.55f, 0.88f) : 0.90f,
			hot ? 0.18f : 1.00f
		);
	}
	if (lvl >= 3)
	{
		AddRing(px, py, 30.0f, 260.0f, 48.0f, 0.26f, 1.0f, 0.75f, 0.28f, 0.85f);
		AddShake(1.6f * power);
	}
}

void excite_fx::OnBumperHit(const TPinballComponent* bumper, const TBall* ball)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0 || !bumper) return;

	EnsureLandmarks();
	float bx = 0.0f, by = 0.0f;
	if (!GetComponentCenter12(bumper, bx, by))
		return;

	float ballX = bx, ballY = by;
	if (ball)
	{
		const vector2 p2 = proj::xform_to_2df(ball->Position);
		ballX = p2.X * 12.0f;
		ballY = p2.Y * 12.0f;
	}

	// Bumper color accent: gold/cyan/magenta cycling like PICS/3.jpg
	const bool isGold = (bumper->GroupName && (strcmp(bumper->GroupName, "a_bump2") == 0 || strcmp(bumper->GroupName, "a_bump6") == 0));
	const bool isViolet = (bumper->GroupName && (strcmp(bumper->GroupName, "a_bump3") == 0 || strcmp(bumper->GroupName, "a_bump7") == 0));
	float cr = isGold ? 1.00f : (isViolet ? 0.85f : 0.30f);
	float cg = isGold ? 0.78f : (isViolet ? 0.42f : 0.88f);
	float cb = isGold ? 0.20f : 1.00f;

	AddGlow(bx, by, 215.0f, 215.0f, 0.18f, cr, cg, cb, 0.48f + 0.10f * lvl);

	if (lvl >= 2)
	{
		const int nSparks = (lvl == 2) ? 10 : (lvl == 3 ? 16 : 22);
		for (int i = 0; i < nSparks; ++i)
		{
			const float ang = FxRandRange(0.0f, 6.28318f);
			const float sp = FxRandRange(750.0f, 2200.0f);
			AddSpark(
				bx + std::cos(ang) * 90.0f,
				by + std::sin(ang) * 90.0f,
				std::cos(ang) * sp,
				std::sin(ang) * sp,
				FxRandRange(0.14f, 0.32f),
				FxRandRange(18.0f, 36.0f),
				cr, cg, cb
			);
		}
		// Crackling lightning arc connecting bumper to ball (PICS/3.jpg & 4.webp)
		AddArc(bx, by, ballX, ballY, 0.14f, 52.0f, cr, cg, cb, 0.95f);
		if (g_attackBumpers12.size() >= 2)
		{
			for (const auto& nb : g_attackBumpers12)
			{
				const float d = std::hypot(nb.first - bx, nb.second - by);
				if (d > 80.0f && d < 760.0f)
					AddArc(bx, by, nb.first, nb.second, 0.16f, 56.0f, cr, cg, cb, 0.72f + 0.10f * lvl);
			}
		}
		AddShake(1.4f);
	}
	if (lvl >= 3)
	{
		AddRing(bx, by, 70.0f, 360.0f, 52.0f, 0.24f, cr, cg, cb, 0.85f);
		SetEventPulse(0.25f, cr, cg, cb);
	}
}

void excite_fx::OnRebounderHit(const TPinballComponent* wall, const TBall* ball)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0 || !wall) return;

	float wx = 0.0f, wy = 0.0f;
	if (!GetComponentCenter12(wall, wx, wy))
		return;
	if (ball)
	{
		const vector2 p2 = proj::xform_to_2df(ball->Position);
		wx = 0.45f * wx + 0.55f * (p2.X * 12.0f);
		wy = 0.45f * wy + 0.55f * (p2.Y * 12.0f);
	}

	AddGlow(wx, wy, 175.0f, 175.0f, 0.16f, 1.0f, 0.38f, 0.18f, 0.55f + 0.12f * lvl);
	if (lvl >= 2)
	{
		const int n = 8 + lvl * 3;
		for (int i = 0; i < n; ++i)
		{
			const float ang = FxRandRange(0.0f, 6.28318f);
			const float sp = FxRandRange(650.0f, 1850.0f);
			AddSpark(wx, wy, std::cos(ang) * sp, std::sin(ang) * sp, FxRandRange(0.14f, 0.28f), FxRandRange(18.0f, 36.0f), 1.0f, 0.52f, 0.18f);
		}
		if (ball)
		{
			const vector2 p2 = proj::xform_to_2df(ball->Position);
			AddArc(wx, wy, p2.X * 12.0f, p2.Y * 12.0f, 0.12f, 62.0f, 1.0f, 0.45f, 0.22f, 0.95f);
		}
		AddShake(1.1f);
	}
	if (lvl >= 3)
	{
		AddRing(wx, wy, 40.0f, 280.0f, 44.0f, 0.20f, 1.0f, 0.45f, 0.18f, 0.72f);
	}
}

void excite_fx::OnTargetHit(const TPinballComponent* target, const TBall* ball)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0) return;

	float tx = 0.0f, ty = 0.0f;
	if (ball)
	{
		const vector2 p2 = proj::xform_to_2df(ball->Position);
		tx = p2.X * 12.0f;
		ty = p2.Y * 12.0f;
	}
	else if (!GetComponentCenter12(target, tx, ty))
	{
		return;
	}

	AddGlow(tx, ty, 130.0f, 130.0f, 0.15f, 0.35f, 1.0f, 0.72f, 0.48f + 0.10f * lvl);
	if (lvl >= 2)
	{
		for (int i = 0; i < 6 + lvl * 2; ++i)
		{
			const float ang = FxRandRange(0.0f, 6.28318f);
			const float sp = FxRandRange(500.0f, 1500.0f);
			AddSpark(tx, ty, std::cos(ang) * sp, std::sin(ang) * sp, FxRandRange(0.12f, 0.26f), FxRandRange(16.0f, 30.0f), 0.35f, 1.0f, 0.72f);
		}
	}
}

void excite_fx::OnFlipperSwing(const TPinballComponent* flipper)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl < 2 || !flipper) return;

	float fx = 0.0f, fy = 0.0f;
	if (!GetComponentCenter12(flipper, fx, fy))
		return;
	const bool isLeft = (flipper->GroupName && strcmp(flipper->GroupName, "a_flip1") == 0);
	const float tipX = isLeft ? fx + 240.0f : fx - 240.0f;
	const float tipY = fy + 95.0f;
	const float rootX = isLeft ? fx - 210.0f : fx + 210.0f;
	const float rootY = fy - 110.0f;

	AddArc(rootX, rootY, tipX, tipY - 120.0f, 0.11f, 52.0f, 0.42f, 0.86f, 1.0f, 0.55f + 0.10f * lvl);
	for (int i = 0; i < 4 + lvl; ++i)
	{
		AddSpark(
			tipX, tipY - 40.0f,
			FxRandRange(-450.0f, 450.0f), FxRandRange(-1150.0f, -350.0f),
			FxRandRange(0.12f, 0.22f), FxRandRange(14.0f, 24.0f),
			0.48f, 0.90f, 1.0f
		);
	}
}

void excite_fx::OnKickbackFire(const TPinballComponent* kickback)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0 || !kickback) return;

	float kx = 0.0f, ky = 0.0f;
	if (!GetComponentCenter12(kickback, kx, ky))
		return;

	AddGlow(kx, ky, 180.0f, 280.0f, 0.28f, 0.35f, 0.92f, 1.0f, 0.95f + 0.15f * lvl);
	if (lvl >= 2)
	{
		for (int i = 0; i < 16 + lvl * 4; ++i)
		{
			AddSpark(kx, ky, FxRandRange(-320.0f, 320.0f), FxRandRange(-2400.0f, -800.0f),
			         FxRandRange(0.18f, 0.38f), FxRandRange(20.0f, 38.0f), 0.45f, 0.92f, 1.0f);
		}
		AddShake(2.2f);
	}
	if (lvl >= 3)
		AddRing(kx, ky, 45.0f, 320.0f, 52.0f, 0.28f, 0.42f, 0.90f, 1.0f, 0.90f);
}

void excite_fx::OnWormholeTransfer(const TPinballComponent* srcSink, const TPinballComponent* dstSink)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0) return;

	auto getSink12 = [](const TPinballComponent* c, float& sx, float& sy) {
		if (const auto* sk = dynamic_cast<const TSink*>(c))
		{
			vector2 p2 = proj::xform_to_2df(sk->BallPosition);
			sx = p2.X * 12.0f;
			sy = p2.Y * 12.0f;
			return true;
		}
		return GetComponentCenter12(c, sx, sy);
	};

	float sx1 = 0.0f, sy1 = 0.0f, sx2 = 0.0f, sy2 = 0.0f;
	if (!getSink12(srcSink, sx1, sy1)) return;
	if (!getSink12(dstSink, sx2, sy2)) { sx2 = sx1; sy2 = sy1; }

	AddGlow(sx1, sy1, 220.0f, 220.0f, 0.35f, 0.72f, 0.38f, 1.0f, 0.95f);
	AddGlow(sx2, sy2, 240.0f, 240.0f, 0.45f, 0.30f, 0.92f, 1.0f, 1.05f);
	AddRing(sx1, sy1, 240.0f, 24.0f, 48.0f, 0.28f, 0.75f, 0.40f, 1.0f, 0.95f);
	AddRing(sx2, sy2, 24.0f, 380.0f, 58.0f, 0.36f, 0.30f, 0.92f, 1.0f, 1.05f);

	if (lvl >= 3 && std::hypot(sx2 - sx1, sy2 - sy1) > 40.0f)
	{
		AddBeam(sx1, sy1, sx2, sy2, 0.42f, 115.0f, 0.62f, 0.50f, 1.0f, 1.05f);
		AddArc(sx1, sy1, sx2, sy2, 0.38f, 95.0f, 0.40f, 0.92f, 1.0f, 1.00f);
		SetEventPulse(0.65f, 0.65f, 0.45f, 1.0f);
		AddShake(2.4f);
	}
	if (lvl >= 2)
	{
		for (int i = 0; i < 16; ++i)
		{
			const float ang = FxRandRange(0.0f, 6.28318f);
			const float sp = FxRandRange(500.0f, 1600.0f);
			AddSpark(sx2, sy2, std::cos(ang) * sp, std::sin(ang) * sp, FxRandRange(0.20f, 0.42f), FxRandRange(20.0f, 36.0f), 0.55f, 0.85f, 1.0f);
		}
	}
}

void excite_fx::OnPortalCapture(const TPinballComponent* comp, bool isGravityWell)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0 || !comp) return;

	float cx = 0.0f, cy = 0.0f;
	if (!GetComponentCenter12(comp, cx, cy))
	{
		EnsureLandmarks();
		cx = isGravityWell ? g_centerX12 : 1200.0f;
		cy = isGravityWell ? 640.0f : 900.0f;
	}

	const float r = isGravityWell ? 0.90f : 0.30f;
	const float g = isGravityWell ? 0.35f : 0.88f;
	const float b = 1.00f;
	AddRing(cx, cy, 340.0f, 30.0f, 52.0f, 0.34f, r, g, b, 1.00f);
	if (lvl >= 3)
	{
		EnsureLandmarks();
		AddBeam(cx, cy, g_centerX12, g_centerY12, 0.40f, 95.0f, r, g, b, 0.85f);
		SetEventPulse(0.55f, r, g, b);
		AddShake(2.0f);
	}
}

void excite_fx::OnEpicEvent(ExciteEpicType type)
{
	const int lvl = options::Options.ExciteLevel.V;
	if (lvl <= 0) return;

	EnsureLandmarks();
	float cr = 0.35f, cg = 0.88f, cb = 1.00f;
	switch (type)
	{
	case ExciteEpicType::RankUp:       cr = 0.35f; cg = 0.88f; cb = 1.00f; break;
	case ExciteEpicType::Multiball:    cr = 0.95f; cg = 0.40f; cb = 1.00f; break;
	case ExciteEpicType::Jackpot:      cr = 1.00f; cg = 0.80f; cb = 0.22f; break;
	case ExciteEpicType::Replay:       cr = 0.32f; cg = 1.00f; cb = 0.65f; break;
	case ExciteEpicType::NewHighScore: cr = 1.00f; cg = 0.86f; cb = 0.28f; break;
	case ExciteEpicType::Hyperspace:   cr = 0.45f; cg = 0.72f; cb = 1.00f; break;
	}

	// Shockwave & vortex surge from center core (intensity capped so center lamps stay vivid & clear)
	AddGlow(g_centerX12, g_centerY12, 780.0f, 780.0f, 0.65f, cr, cg, cb, 0.36f + 0.06f * lvl);
	AddRing(g_centerX12, g_centerY12, 80.0f, 1850.0f, 95.0f, 0.65f, cr, cg, cb, 0.95f);
	if (lvl >= 3)
		AddRing(g_centerX12, g_centerY12, 40.0f, 2400.0f, 75.0f, 0.85f, 1.0f, 0.92f, 0.75f, 0.85f);

	SetEventPulse(lvl >= 4 ? 1.25f : 0.90f, cr, cg, cb);
	AddShake(lvl >= 4 ? 4.2f : 2.8f);

	if (lvl >= 3)
	{
		g_laserSweepTimer = 0.85f;
		// Overhead energy tractor beam into the center core (PICS/2.png inspired)
		AddBeam(g_centerX12 - 750.0f, 340.0f, g_centerX12, g_centerY12, 0.65f, 105.0f, cr, cg, cb, 0.78f);
		AddBeam(g_centerX12 + 750.0f, 340.0f, g_centerX12, g_centerY12, 0.65f, 105.0f, 0.40f, 0.92f, 1.0f, 0.78f);
	}

	const int sparks = lvl >= 4 ? 48 : (lvl == 3 ? 32 : 18);
	for (int i = 0; i < sparks; ++i)
	{
		const float ang = FxRandRange(0.0f, 6.28318f);
		const float sp = FxRandRange(800.0f, 3100.0f);
		AddSpark(g_centerX12, g_centerY12, std::cos(ang) * sp, std::sin(ang) * sp,
		         FxRandRange(0.35f, 0.75f), FxRandRange(24.0f, 50.0f), cr, cg, cb);
	}
}

float excite_fx::GetTime() { return g_fxTime; }
float excite_fx::GetBallEnergy() { return g_ballEnergy; }
float excite_fx::GetEventPulse() { return g_eventPulse; }

void excite_fx::GetEventTint(float& r, float& g, float& b)
{
	r = g_eventR;
	g = g_eventG;
	b = g_eventB;
}

void excite_fx::GetCameraShake12(float& outX12, float& outY12)
{
	outX12 = g_shakeX12;
	outY12 = g_shakeY12;
}

void excite_fx::GetCenterCore12(float& outX12, float& outY12, float& outRadius12)
{
	EnsureLandmarks();
	outX12 = g_centerX12;
	outY12 = g_centerY12;
	outRadius12 = g_centerR12;
}

int excite_fx::GetActiveRankLevel()
{
	if (!pb::MainTable)
		return 0;
	EnsureLandmarks();
	if (g_middleCircle)
		return std::clamp(g_middleCircle->Message(MessageCode::TLightGroupGetOnCount, 0.0f), 0, 9);
	return 0;
}

int excite_fx::GetBallTrailCount(int ballIdx)
{
	if (ballIdx < 0 || ballIdx >= MaxBalls)
		return 0;
	return g_trails[ballIdx].Count;
}

const ExciteTrailSample* excite_fx::GetBallTrailPoints(int ballIdx)
{
	if (ballIdx < 0 || ballIdx >= MaxBalls)
		return nullptr;
	return g_trails[ballIdx].Samples;
}

const ExciteSpark* excite_fx::GetSparks(int& count) { count = g_sparkCount; return g_sparks; }
const ExciteRing* excite_fx::GetRings(int& count) { count = g_ringCount; return g_rings; }
const ExciteArc* excite_fx::GetArcs(int& count) { count = g_arcCount; return g_arcs; }
const ExciteBeam* excite_fx::GetBeams(int& count) { count = g_beamCount; return g_beams; }
const ExciteGlow* excite_fx::GetGlows(int& count) { count = g_glowCount; return g_glows; }
