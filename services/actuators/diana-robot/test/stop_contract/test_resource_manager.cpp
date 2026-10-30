// Exercise the exact patched ResourceManager against the injected SDK plugin only.
#include <fstream>
#include <sstream>
#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include <hardware_interface/resource_manager.hpp>
TEST(ResourceManagerStop, UnavailableAllowsOnlyReleaseOfExistingClaims) {
  std::ifstream input("/audit/mock.urdf"); std::stringstream xml; xml<<input.rdbuf();
  ASSERT_NE(xml.str().find("diana_stop_test/InjectedDiana"),std::string::npos);
  ASSERT_EQ(xml.str().find("diana_hardware/DianaHardwareInterface"),std::string::npos);
  setenv("DIANA_TEST_FAULT","/tmp/rm-negative-fault",1);
  std::ofstream("/tmp/rm-negative-fault")<<"";
  hardware_interface::ResourceManager manager(xml.str(),true,true);
  std::vector<std::string> effort;
  std::vector<hardware_interface::LoanedCommandInterface> claims;
  for(size_t i=1;i<=7;++i) {
    effort.push_back("arm_diana3_joint"+std::to_string(i)+"/effort");
    claims.push_back(manager.claim_command_interface(effort.back()));
    ASSERT_TRUE(manager.command_interface_is_claimed(effort.back()));
  }
  ASSERT_TRUE(manager.prepare_command_mode_switch(effort,{}));
  ASSERT_TRUE(manager.perform_command_mode_switch(effort,{}));
  std::ofstream("/tmp/rm-negative-fault")<<"read";
  manager.read(rclcpp::Time(0),rclcpp::Duration(0,0));
  ASSERT_FALSE(manager.command_interface_is_available(effort.front()));
  EXPECT_FALSE(manager.prepare_command_mode_switch({effort.front()},{}));
  EXPECT_FALSE(manager.prepare_command_mode_switch({effort.front()},effort));
  EXPECT_FALSE(manager.prepare_command_mode_switch({},{"missing/effort"}));
  EXPECT_TRUE(manager.prepare_command_mode_switch({},effort));
  EXPECT_TRUE(manager.perform_command_mode_switch({},effort));
  claims.clear();
  // Public is_claimed() masks unavailable interfaces. This behavior checks the underlying map:
  // a second release is rejected because every actual LoanedCommandInterface was destroyed.
  EXPECT_FALSE(manager.prepare_command_mode_switch({},effort));
}
int main(int argc,char** argv) {
  testing::InitGoogleTest(&argc,argv);rclcpp::init(argc,argv);
  int result=RUN_ALL_TESTS();rclcpp::shutdown();return result;
}
