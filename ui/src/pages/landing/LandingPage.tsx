import LandingNavbar from "./LandingNavbar";
import HeroSection from "./HeroSection";
import WorkflowSection from "./WorkflowSection";
import FeaturesSection from "./FeaturesSection";
import LandingIntegrations from "./LandingIntegrations";
import TrustSection from "./TrustSection";
import CTASection from "./CTASection";
import LandingFooter from "./LandingFooter";

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-white">
      <LandingNavbar />
      <HeroSection />
      <WorkflowSection />
      <FeaturesSection />
      <LandingIntegrations />
      <TrustSection />
      <CTASection />
      <LandingFooter />
    </div>
  );
}
