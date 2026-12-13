#pragma once

class TBall;
class TPinballComponent;

struct ExciteTrailSample
{
	float X12 = 0.0f;
	float Y12 = 0.0f;
	float Depth = 0.5f;
	float Speed = 0.0f;
	float Age = 0.0f;
	bool BreakSegment = false;
};

struct ExciteSpark
{
	float X12 = 0.0f;
	float Y12 = 0.0f;
	float Vx12 = 0.0f;
	float Vy12 = 0.0f;
	float Age = 0.0f;
	float MaxLife = 0.0f;
	float Size12 = 10.0f;
	float R = 1.0f, G = 1.0f, B = 1.0f;
};

struct ExciteRing
{
	float X12 = 0.0f;
	float Y12 = 0.0f;
	float StartR12 = 40.0f;
	float EndR12 = 300.0f;
	float Thickness12 = 40.0f;
	float Age = 0.0f;
	float MaxLife = 0.0f;
	float R = 0.3f, G = 0.85f, B = 1.0f;
	float Intensity = 1.0f;
};

struct ExciteArc
{
	float X1_12 = 0.0f, Y1_12 = 0.0f;
	float X2_12 = 0.0f, Y2_12 = 0.0f;
	float Age = 0.0f;
	float MaxLife = 0.0f;
	float Width12 = 60.0f;
	float Seed = 0.0f;
	float R = 0.35f, G = 0.88f, B = 1.0f;
	float Intensity = 1.0f;
};

struct ExciteBeam
{
	float X1_12 = 0.0f, Y1_12 = 0.0f;
	float X2_12 = 0.0f, Y2_12 = 0.0f;
	float Age = 0.0f;
	float MaxLife = 0.0f;
	float Width12 = 120.0f;
	float R = 0.3f, G = 0.85f, B = 1.0f;
	float Intensity = 1.0f;
};

struct ExciteGlow
{
	float X12 = 0.0f;
	float Y12 = 0.0f;
	float RadiusX12 = 120.0f;
	float RadiusY12 = 120.0f;
	float Age = 0.0f;
	float MaxLife = 0.0f;
	float R = 1.0f, G = 0.7f, B = 0.25f;
	float Intensity = 1.0f;
};

enum class ExciteEpicType
{
	RankUp,
	Multiball,
	Jackpot,
	Replay,
	NewHighScore,
	Hyperspace,
};

class excite_fx
{
public:
	static constexpr int MaxBalls = 8;
	static constexpr int TrailCapacity = 28;

	static void Reset();
	static void Update(double dtSec);

	// Gameplay visual notification hooks (strictly visual, zero physics side effects)
	static void OnPlungerLaunch(float boostNorm, float x12, float y12);
	static void OnBumperHit(const TPinballComponent* bumper, const TBall* ball);
	static void OnRebounderHit(const TPinballComponent* wall, const TBall* ball);
	static void OnTargetHit(const TPinballComponent* target, const TBall* ball);
	static void OnFlipperSwing(const TPinballComponent* flipper);
	static void OnKickbackFire(const TPinballComponent* kickback);
	static void OnWormholeTransfer(const TPinballComponent* srcSink, const TPinballComponent* dstSink);
	static void OnPortalCapture(const TPinballComponent* comp, bool isGravityWell);
	static void OnEpicEvent(ExciteEpicType type);

	// Read-only state consumed by hd_renderer
	static float GetTime();
	static float GetBallEnergy();
	static float GetEventPulse();
	static void GetEventTint(float& r, float& g, float& b);
	static void GetCameraShake12(float& outX12, float& outY12);
	static void GetCenterCore12(float& outX12, float& outY12, float& outRadius12);
	static int GetActiveRankLevel();

	static int GetBallTrailCount(int ballIdx);
	static const ExciteTrailSample* GetBallTrailPoints(int ballIdx);

	static const ExciteSpark* GetSparks(int& count);
	static const ExciteRing* GetRings(int& count);
	static const ExciteArc* GetArcs(int& count);
	static const ExciteBeam* GetBeams(int& count);
	static const ExciteGlow* GetGlows(int& count);
};
